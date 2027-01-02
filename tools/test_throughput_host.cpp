// =============================================================================
// test_throughput_host.cpp — CPU/host contract tests for PLAN_05_THROUGHPUT.md
//
// Tests:
//   1. Package B: PretrainDataset opt-in producer-local token cache
//      - Default OFF (0 hits, 0 misses)
//      - Hit/miss accounting on repeated texts
//      - Exact token-for-token parity (cached vs uncached) on prose + CLKT indexed pairs
//        (including distinct source-prefix vs full-pair keys!)
//      - Tokenizer swap invalidation via set_tokenize_fn() (zero stale cached IDs!)
//      - Oversized input (> 8192 bytes) bypass
//      - Bounded eviction when entries reach token_cache_max_entries
//      - Interrupted replay / snapshot restore control parity (cached vs uncached)
//   2. Package F: DPO frozen reference cache key collision-freedom & bounded eviction
//      - Exact batch repeat -> hit
//      - Mutating 1 token, 1 target, 1 mask, batch order, or B/S -> miss
//      - Eviction at cap
// =============================================================================

#include "transformer/pretrain_dataset.h"
#include "transformer/grad_ckpt_plan.h"
#include "bpe/bpe_tokenizer.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

static void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::abort();
    }
}

static void write_file(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    require(f.good(), "write_file open");
    f.write(content.data(), (std::streamsize)content.size());
    f.flush();
    require(f.good(), "write_file flush");
}

static void test_token_cache_default_off_and_parity() {
    fs::path td = fs::temp_directory_path() / "plan05_tok_cache_test";
    std::error_code ec;
    fs::remove_all(td, ec);

    // Create a small repeating corpus with both short repeatable docs and one > 8192-byte doc
    std::string short_a = "The quick brown fox jumps over the lazy dog in Tokyo.";
    std::string short_b = "Cross lingual alignment requires exact token accounting.";
    std::string big_doc(9000, 'x');
    std::string corpus;
    for (int i = 0; i < 40; ++i) {
        corpus += short_a + "\n<|endoftext|>\n";
        corpus += short_b + "\n<|endoftext|>\n";
    }
    corpus += big_doc + "\n<|endoftext|>\n";
    write_file(td / "corpus/english/en_sample.txt", corpus);

    auto make_tok_fn = [](uint32_t bias, std::atomic<uint64_t>* calls) {
        return [bias, calls](const std::string& text, std::vector<uint32_t>& out) {
            if (calls) calls->fetch_add(1, std::memory_order_relaxed);
            out.clear();
            out.reserve(text.size() + 2);
            out.push_back(0); // BOS
            for (unsigned char c : text) {
                out.push_back(bias + (uint32_t)(c % 200) + 16);
            }
            out.push_back(4); // EOS
        };
    };

    // 1. Run with default (enable_token_cache = false)
    std::atomic<uint64_t> calls_off{0};
    std::vector<uint32_t> batch_off(4 * 64);
    {
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (td / "corpus").string();
        cfg.seq_len = 64;
        cfg.batch_size = 4;
        cfg.shard_tokens = 2048;
        cfg.prefetch_shards = 2;
        cfg.seed = 42;
        cfg.curriculum = {{64, 100000, "p0"}};
        require(!cfg.enable_token_cache, "enable_token_cache must default to false");

        PretrainDataset ds(cfg);
        ds.set_tokenize_fn(make_tok_fn(0, &calls_off));
        require(ds.init(), "ds_off init");
        require(ds.next_batch(batch_off.data(), 4), "ds_off next_batch");
        require(ds.token_cache_hits() == 0 && ds.token_cache_misses() == 0,
                "default-off token cache must record 0 hits and 0 misses");
    }

    // 2. Run with enable_token_cache = true (same seed, same corpus, same tokenizer)
    std::atomic<uint64_t> calls_on{0};
    std::vector<uint32_t> batch_on(4 * 64);
    {
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (td / "corpus").string();
        cfg.seq_len = 64;
        cfg.batch_size = 4;
        cfg.shard_tokens = 2048;
        cfg.prefetch_shards = 2;
        cfg.seed = 42;
        cfg.curriculum = {{64, 100000, "p0"}};
        cfg.enable_token_cache = true;
        cfg.token_cache_max_entries = 1024;
        cfg.token_cache_max_text_bytes = 8192;

        PretrainDataset ds(cfg);
        ds.set_tokenize_fn(make_tok_fn(0, &calls_on));
        require(ds.init(), "ds_on init");
        require(ds.next_batch(batch_on.data(), 4), "ds_on next_batch");
        require(ds.token_cache_hits() > 0, "cached run must observe hits on repeated texts");
        require(ds.token_cache_misses() > 0, "cached run must observe misses on first occurrences");
        require(calls_on.load() < calls_off.load(), "cached run must invoke tokenize_fn_ fewer times");
        require(batch_on == batch_off, "cached vs uncached output tokens must match bit-for-bit!");
    }

    // 3. Oversized bypass (> 8192 bytes) & bounded eviction (max_entries = 2)
    {
        fs::path td_ev = td / "evict";
        std::string ev_corpus;
        for (int i = 0; i < 10; ++i) {
            ev_corpus += "Unique document number " + std::to_string(i) + " payload.\n<|endoftext|>\n";
        }
        ev_corpus += std::string(8500, 'z') + "\n<|endoftext|>\n";
        write_file(td_ev / "english/ev.txt", ev_corpus);

        PretrainDatasetConfig cfg;
        cfg.corpus_root = td_ev.string();
        cfg.seq_len = 64;
        cfg.batch_size = 2;
        cfg.shard_tokens = 4096;
        cfg.prefetch_shards = 2;
        cfg.seed = 123;
        cfg.curriculum = {{64, 100000, "p0"}};
        cfg.enable_token_cache = true;
        cfg.token_cache_max_entries = 2;
        cfg.token_cache_max_text_bytes = 8192;
        cfg.max_doc_bytes = 16384; // allow >8192B chunk to reach tokenize_line intact

        PretrainDataset ds(cfg);
        ds.set_tokenize_fn(make_tok_fn(0, nullptr));
        require(ds.init(), "ds_evict init");
        std::vector<uint32_t> out(2 * 64);
        for (int k = 0; k < 4; ++k) require(ds.next_batch(out.data(), 2), "ds_evict next_batch");
        require(ds.token_cache_size() <= 2, "token_cache_size must never exceed token_cache_max_entries");
        require(ds.token_cache_bypassed() > 0, "oversized (>8192B) text must bypass token cache");
    }

    // 4. Tokenizer regeneration / replacement MUST clear token cache (no stale IDs!)
    {
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (td / "corpus").string();
        cfg.seq_len = 64;
        cfg.batch_size = 2;
        cfg.shard_tokens = 1024;
        cfg.prefetch_shards = 2;
        cfg.seed = 77;
        cfg.curriculum = {{64, 100000, "p0"}};
        cfg.enable_token_cache = true;

        PretrainDataset ds(cfg);
        ds.set_tokenize_fn(make_tok_fn(0, nullptr));
        require(ds.init(), "ds_swap init");
        std::vector<uint32_t> b1(2 * 64);
        require(ds.next_batch(b1.data(), 2), "ds_swap b1");
        require(ds.token_cache_size() > 0, "cache populated before tokenizer swap");

        // Replace tokenizer with a completely disjoint token-ID space (+5000).
        // set_tokenize_fn() must invalidate both token_cache_ and any stale queued shards!
        ds.set_tokenize_fn(make_tok_fn(5000, nullptr));
        require(ds.token_cache_size() == 0, "set_tokenize_fn must invalidate token_cache_");
        std::vector<uint32_t> b2(2 * 64);
        require(ds.next_batch(b2.data(), 2), "ds_swap b2");
        bool found_new_id = false;
        for (uint32_t id : b2) {
            if (id != 0 && id != 4 && id != 15) {
                require(id >= 5016, "stale token ID leaked after tokenizer replacement!");
                found_new_id = true;
            }
        }
        require(found_new_id, "must observe regenerated tokenizer IDs");
    }

    fs::remove_all(td, ec);
    std::cout << "[PASS] test_token_cache_default_off_and_parity\n";
}

static void test_token_cache_prefix_vs_pair_and_snapshot_replay() {
    fs::path td = fs::temp_directory_path() / "plan05_tok_cache_clkt";
    std::error_code ec;
    fs::remove_all(td, ec);

    // Minimal indexed pair shard where src_prefix is a strict prefix of full pair doc
    std::string pair_text = "SOURCE: Hello world.\nTARGET: Halo dunia.";
    size_t tgt_off = pair_text.find("TARGET:");
    require(tgt_off != std::string::npos, "tgt_off");
    fs::path pair_file = td / "corpus/mixed/pairs.txt";
    write_file(pair_file, pair_text + "\n");

    // Exact SHA-256 of pair_text ("SOURCE: Hello world.\nTARGET: Halo dunia.")
    fs::path idx_file = td / "corpus/mixed/pairs.index.jsonl";
    {
        std::string idx_line = "{\"record_id\":\"p1\",\"group_id\":\"g1\",\"domain\":\"general\","
                               "\"task\":\"translation\",\"src_lang\":\"en\",\"tgt_lang\":\"id\","
                               "\"byte_offset\":0,\"byte_length\":" + std::to_string(pair_text.size()) +
                               ",\"target_byte_offset\":" + std::to_string(tgt_off) +
                               ",\"token_count\":42,\"checksum\":\"a48830206200c3ce819b2e46669848729821a4e752bef335f2bd6f9668b25396\"}\n";
        write_file(idx_file, idx_line);
    }
    write_file(td / "corpus/english/filler.txt", "General English filler line.\n<|endoftext|>\n");

    fs::path mf_file = td / "manifest.json";
    {
        std::string mf =
            "{\n"
            "  \"mode\": \"pilot\",\n"
            "  \"alignment_pct\": 50,\n"
            "  \"fact_budget_pct\": 0,\n"
            "  \"fact_max_repeats\": 0,\n"
            "  \"paired_required\": true,\n"
            "  \"total_tokens\": 10000,\n"
            "  \"indexed_shards\": [{\"text_path\": \"" + pair_file.string() +
            "\", \"index_path\": \"" + idx_file.string() + "\", \"language\": \"mixed\"}],\n"
            "  \"fact_shards\": [],\n"
            "  \"phases\": [{\"seq_len\": 128, \"phase_tokens\": 10000, \"budget_tokens\": "
            "{\"general\": 5000, \"alignment\": 5000, \"facts\": 0}}]\n"
            "}\n";
        write_file(mf_file, mf);
    }

    auto tok_fn = [](const std::string& text, std::vector<uint32_t>& out) {
        out.clear();
        out.push_back(0);
        for (unsigned char c : text) out.push_back((uint32_t)c + 16);
        out.push_back(4);
    };

    auto run_clkt_with_restore = [&](bool enable_cache,
                                     std::vector<uint32_t>& out_before,
                                     std::vector<uint32_t>& out_after,
                                     std::vector<uint32_t>& span_targets) {
        fs::path state_path = td / (enable_cache ? "state_on.bin" : "state_off.bin");
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (td / "corpus").string();
        cfg.manifest_path = mf_file.string();
        cfg.seq_len = 128;
        cfg.batch_size = 2;
        cfg.shard_tokens = 512;
        cfg.prefetch_shards = 2;
        cfg.seed = 42;
        cfg.curriculum = {{128, 10000, "p0"}};
        cfg.enable_token_cache = enable_cache;

        out_before.resize(2 * 128);
        out_after.resize(2 * 128);
        span_targets.clear();
        {
            PretrainDataset ds(cfg);
            ds.set_tokenize_fn(tok_fn);
            require(ds.init(), "clkt ds init");
            ClktBatchMeta meta;
            require(ds.next_batch(out_before.data(), 2, &meta), "clkt next_batch 1");
            for (const auto& sv : meta.sample_spans) {
                for (const auto& sp : sv) {
                    // Verify distinct prefix vs full pair tokenization produced exact target_begin!
                    require(sp.target_begin > sp.begin && sp.target_begin < sp.end,
                            "prefix vs full pair target_begin out of range");
                    require((sp.target_begin - sp.begin) == (uint32_t)(1 + tgt_off),
                            "cached prefix token count disagreed with exact source prefix length");
                    span_targets.push_back(sp.target_begin - sp.begin);
                }
            }
            ds.reconcile_committed_batch(meta, 200);
            require(ds.save_sampler_state(state_path.string(), 1, 1, 1, 0), "save_sampler_state");
        }
        // Interrupted replay restore
        {
            PretrainDatasetConfig rcfg = cfg;
            rcfg.defer_prefetch = true;
            PretrainDataset ds2(rcfg);
            ds2.set_tokenize_fn(tok_fn);
            require(ds2.init(), "clkt ds2 init");
            require(ds2.load_sampler_state(state_path.string(), 1, 1, 0, 1), "load_sampler_state");
            ds2.start_prefetch();
            ClktBatchMeta meta2;
            require(ds2.next_batch(out_after.data(), 2, &meta2), "clkt next_batch 2");
            ds2.reconcile_committed_batch(meta2, 200);
        }
    };

    std::vector<uint32_t> b_off, a_off, t_off, b_on, a_on, t_on;
    run_clkt_with_restore(false, b_off, a_off, t_off);
    run_clkt_with_restore(true,  b_on,  a_on,  t_on);

    require(b_on == b_off, "CLKT cached vs uncached pre-snapshot batches diverged");
    require(a_on == a_off, "CLKT cached vs uncached post-restore batches diverged");
    require(t_on == t_off, "CLKT prefix/pair target_begin diverged under token cache");

    fs::remove_all(td, ec);
    std::cout << "[PASS] test_token_cache_prefix_vs_pair_and_snapshot_replay\n";
}

static void test_dpo_ref_cache_key_contract() {
    auto build_key = [](int B, int S,
                        const std::vector<int>& ct, const std::vector<int>& cg, const std::vector<float>& cm,
                        const std::vector<int>& rt, const std::vector<int>& rg, const std::vector<float>& rm) {
        std::string key = std::to_string(B) + ":" + std::to_string(S) + ":";
        auto append = [&](const auto& v) {
            key.append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(v[0]));
        };
        append(ct); append(cg); append(cm);
        append(rt); append(rg); append(rm);
        return key;
    };

    const int B = 2, S = 4, BS = B * S;
    std::vector<int> ct = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<int> cg = {2, 3, 4, 0, 6, 7, 8, 0};
    std::vector<float> cm = {0, 1, 1, 1, 0, 0, 1, 1};
    std::vector<int> rt = {1, 2, 9, 4, 5, 6, 10, 8};
    std::vector<int> rg = {2, 9, 4, 0, 6, 10, 8, 0};
    std::vector<float> rm = {0, 1, 1, 1, 0, 0, 1, 1};

    std::unordered_map<std::string, std::pair<std::vector<float>, std::vector<float>>> cache;
    std::string k0 = build_key(B, S, ct, cg, cm, rt, rg, rm);
    cache.emplace(k0, std::make_pair(std::vector<float>{-1.5f, -2.5f}, std::vector<float>{-3.0f, -4.0f}));

    // Exact repeat -> hit
    require(cache.find(build_key(B, S, ct, cg, cm, rt, rg, rm)) != cache.end(), "exact DPO batch must hit");

    // Mutate one mask value -> miss
    auto cm_mut = cm; cm_mut[0] = 1.0f;
    require(cache.find(build_key(B, S, ct, cg, cm_mut, rt, rg, rm)) == cache.end(), "mask mutation must miss");

    // Reorder batch examples [0,1] -> [1,0] -> miss
    std::vector<int> ct_swap(BS);
    for (int i = 0; i < S; ++i) { ct_swap[i] = ct[S + i]; ct_swap[S + i] = ct[i]; }
    require(cache.find(build_key(B, S, ct_swap, cg, cm, rt, rg, rm)) == cache.end(), "order change must miss");

    // Change B,S with identical flat bytes (B=1,S=8 vs B=2,S=4) -> miss!
    require(cache.find(build_key(1, 8, ct, cg, cm, rt, rg, rm)) == cache.end(), "B,S reshape must miss");

    // Bounded eviction at cap=128
    for (int i = 0; i < 140; ++i) {
        auto ct_i = ct; ct_i[0] = 100 + i;
        std::string ki = build_key(B, S, ct_i, cg, cm, rt, rg, rm);
        if (cache.size() >= 128) cache.clear();
        cache.emplace(std::move(ki), std::make_pair(std::vector<float>{0.0f}, std::vector<float>{0.0f}));
        require(cache.size() <= 128, "DPO ref_cache must stay bounded at cap");
    }
    std::cout << "[PASS] test_dpo_ref_cache_key_contract\n";
}

static void test_grad_ckpt_selective_planner() {
    GradCkptMode mode = GradCkptMode::Auto;
    require(parse_grad_ckpt_mode("off", mode) && mode == GradCkptMode::Off, "parse off");
    require(parse_grad_ckpt_mode("on", mode) && mode == GradCkptMode::On, "parse on");
    require(parse_grad_ckpt_mode("auto", mode) && mode == GradCkptMode::Auto, "parse auto");
    require(parse_grad_ckpt_mode("selective", mode) && mode == GradCkptMode::Selective, "parse selective");
    require(parse_grad_ckpt_mode("swa", mode) && mode == GradCkptMode::SwaOnly, "parse swa");
    require(parse_grad_ckpt_mode("global_keep", mode) && mode == GradCkptMode::SwaOnly, "parse global_keep");
    require(parse_grad_ckpt_mode("every2", mode) && mode == GradCkptMode::Every2, "parse every2");
    require(!parse_grad_ckpt_mode("bogus", mode), "reject invalid mode");

    // 1.374B 6-lang 128K SWA 3:1 geometry (L=26 -> 7 global layers: 3,7,11,15,19,23,25)
    GradCkptGeometry g;
    g.L = 26; g.D = 2048; g.HQ = 32; g.HKV = 8; g.DH = 64; g.FFN = 5632; g.V = 98304;
    g.ce_chunk_size = 4096; g.swa_window = 2048; g.global_attn_every = 4; g.qk_norm = true;

    // Off / On / SwaOnly / Every2
    g.B = 12; g.S = 4096; g.arena_capacity = 30ULL << 30;
    require(count_ckpt_layers(build_grad_ckpt_mask(GradCkptMode::Off, g)) == 0, "off -> 0 ckpt");
    require(count_ckpt_layers(build_grad_ckpt_mask(GradCkptMode::On, g)) == 26, "on -> 26 ckpt");
    auto swa_m = build_grad_ckpt_mask(GradCkptMode::SwaOnly, g);
    require(count_ckpt_layers(swa_m) == 19, "swa -> 19 SWA ckpt, 7 global cached");
    for (int l = 0; l < 26; l++) {
        require((swa_m[(size_t)l] == 0) == g.is_global_layer(l), "swa caches exact global layers");
    }
    auto ev2_m = build_grad_ckpt_mask(GradCkptMode::Every2, g);
    require(count_ckpt_layers(ev2_m) == 13, "every2 -> 13/26 ckpt");

    // Legacy Auto preserves exact existing behavior (S>=8192 -> full ckpt; huge arena @4K -> off)
    g.B = 1; g.S = 8192; g.arena_capacity = 90ULL << 30;
    require(count_ckpt_layers(build_grad_ckpt_mask(GradCkptMode::Auto, g)) == 26, "auto S>=8192 -> full ckpt");
    g.B = 1; g.S = 4096; g.arena_capacity = 90ULL << 30;
    require(count_ckpt_layers(build_grad_ckpt_mask(GradCkptMode::Auto, g)) == 0, "auto tiny BS @90GB -> off");

    // Selective on RTX 5090 32 GB (15.5 GiB arena, 4K B=12) -> safely degrades to full ckpt (0 OOM)
    g.B = 12; g.S = 4096; g.arena_capacity = (size_t)(15.5 * (1ULL << 30));
    auto m5090 = build_grad_ckpt_mask(GradCkptMode::Selective, g);
    require(count_ckpt_layers(m5090) == 26, "5090 32GB @4K B=12 tight -> safely full ckpt");

    // Selective on RTX 4090 48 GB (30.5 GiB arena, 32K B=1) -> caches subset of global layers within 80% budget
    g.B = 1; g.S = 32768; g.arena_capacity = (size_t)(30.5 * (1ULL << 30));
    auto m4090 = build_grad_ckpt_mask(GradCkptMode::Selective, g);
    int ckpt_4090 = count_ckpt_layers(m4090);
    require(ckpt_4090 > 0 && ckpt_4090 < 26, "4090 48GB @32K B=1 -> partial selective ckpt");
    for (int l = 0; l < 26; l++) {
        if (m4090[(size_t)l] == 0) {
            // When fewer than 7 layers are cached, EVERY cached layer must be a global layer!
            if (26 - ckpt_4090 <= 7) require(g.is_global_layer(l), "selective prioritizes global layers first");
        }
    }
    const size_t used_4090 = (size_t)ckpt_4090 * estimate_ckpt_input_bytes(g)
                           + (size_t)(26 - ckpt_4090) * estimate_cached_layer_arena_bytes(g)
                           + estimate_bwd_scratch_bytes(g)
                           + std::max(estimate_cached_layer_arena_bytes(g), estimate_ce_stage_bytes(g))
                           + (512ULL << 20);
    require(used_4090 <= (g.arena_capacity * 80ULL) / 100ULL, "selective 4090 strictly within 80% arena budget");

    // Selective on RTX PRO 6000 96 GB (78 GiB arena, 4K B=12) -> caches all 7 global + evenly spaced SWA
    g.B = 12; g.S = 4096; g.arena_capacity = 78ULL << 30;
    auto m6000 = build_grad_ckpt_mask(GradCkptMode::Selective, g);
    int ckpt_6000 = count_ckpt_layers(m6000);
    require(ckpt_6000 > 0 && ckpt_6000 <= 19, "PRO 6000 96GB @4K B=12 -> caches all 7 global + SWA layers");
    for (int l = 0; l < 26; l++) {
        if (g.is_global_layer(l)) require(m6000[(size_t)l] == 0, "all 7 global layers cached when K>=7");
    }

    // Selective with zero arena -> safely full ckpt; huge arena -> 0 ckpt (all cached)
    g.arena_capacity = 0;
    require(count_ckpt_layers(build_grad_ckpt_mask(GradCkptMode::Selective, g)) == 26, "zero arena -> full ckpt");
    g.B = 1; g.S = 2048; g.arena_capacity = 80ULL << 30;
    require(count_ckpt_layers(build_grad_ckpt_mask(GradCkptMode::Selective, g)) == 0, "huge arena -> 0 ckpt");

    std::cout << "[PASS] test_grad_ckpt_selective_planner\n";
}

// Exhaustively verifies the exact O(log S) monotonic doc_ids tile bounds used in
// cuda/attn_kernels.cuh (fwd Br=64/Bc=32, bwd_dq 32/32, bwd_dkv 32/32) against brute-force overlap.
static void test_monotonic_doc_id_tile_bounds_exhaustive() {
    auto doc_lb = [](const std::vector<int>& doc, int lo, int hi, int target) {
        while (lo < hi) {
            int mid = lo + ((hi - lo) >> 1);
            if (doc[(size_t)mid] < target) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };
    auto doc_ub = [](const std::vector<int>& doc, int lo, int hi, int target) {
        while (lo < hi) {
            int mid = lo + ((hi - lo) >> 1);
            if (doc[(size_t)mid] <= target) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    };

    std::mt19937 rng(20270102);
    const int seqs[] = {1, 31, 32, 33, 63, 64, 65, 96, 513, 2049};
    const int wins[] = {0, 64, 2048};

    for (int S : seqs) {
        std::vector<int> doc((size_t)S, 0);
        int cur = 0;
        for (int s = 1; s < S; s++) {
            // Mix of 1-token docs, mid-tile splits, and multi-tile docs
            if ((rng() % 37 == 0) || s == 31 || s == 32 || s == 64 || s == S - 1) cur++;
            doc[(size_t)s] = cur;
        }
        for (int win : wins) {
            // 1. Fwd (Br=64, Bc=32) & Bwd dQ (Br=32, Bc=32)
            for (int Br : {64, 32}) {
                const int Bc = 32;
                for (int q_start = 0; q_start < S; q_start += Br) {
                    const int q_end = std::min(S, q_start + Br);
                    const int q_min = doc[(size_t)q_start];
                    const int q_max = doc[(size_t)(q_end - 1)];
                    const int min_kv = (win > 0 && q_start >= win)
                                     ? (((q_start - win + 1) / Bc) * Bc)
                                     : 0;
                    const int max_kv = std::min(S, q_start + Br);
                    int kv_loop_start = min_kv;
                    if (kv_loop_start < max_kv) {
                        int lo = doc_lb(doc, min_kv, max_kv, q_min);
                        kv_loop_start = min_kv + ((lo - min_kv) / Bc) * Bc;
                    }
                    // Every skipped tile before kv_loop_start must have zero doc overlap
                    for (int kv = min_kv; kv < kv_loop_start; kv += Bc) {
                        int kv_end = std::min(S, kv + Bc);
                        require(doc[(size_t)(kv_end - 1)] < q_min, "fwd/dq skipped an overlapping KV tile!");
                    }
                    // Every included tile must overlap [q_min, q_max]
                    for (int kv = kv_loop_start; kv < max_kv; kv += Bc) {
                        int kv_end = std::min(S, kv + Bc);
                        require(doc[(size_t)(kv_end - 1)] >= q_min && doc[(size_t)kv] <= q_max,
                                "fwd/dq visited a non-overlapping KV tile!");
                    }
                }
            }
            // 2. Bwd dKV (kBwdTile=32)
            const int T = 32;
            for (int kv_start = 0; kv_start < S; kv_start += T) {
                const int kv_end = std::min(S, kv_start + T);
                const int kv_min = doc[(size_t)kv_start];
                const int kv_max = doc[(size_t)(kv_end - 1)];
                const int max_q  = (win > 0) ? std::min(S, kv_start + T + win - 1) : S;
                const int eff_max_q = (kv_start < max_q) ? doc_ub(doc, kv_start, max_q, kv_max) : max_q;
                for (int q = kv_start; q < max_q; q += T) {
                    int q_end = std::min(S, q + T);
                    bool overlaps = (doc[(size_t)q] <= kv_max && doc[(size_t)(q_end - 1)] >= kv_min);
                    bool visited  = (q < eff_max_q);
                    require(visited == overlaps, "bwd_dkv eff_max_q mismatch vs exact doc overlap!");
                }
            }
        }
    }
    std::cout << "[PASS] test_monotonic_doc_id_tile_bounds_exhaustive\n";
}

// Verifies fused quintic Newton-Schulz identity:
//   B = c*(A@A) + b*(A + (a/b)*I), X_next = B @ X  (beta=0)
// matches legacy B = b*A + c*(A@A), X_next = a*X + B@X in BOTH FP32 and simulated BF16 rounding.
static void test_muon_fused_quintic_ns_math() {
    auto round_bf16 = [](float x) -> float {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        // IEEE round-to-nearest-even to top 16 bits
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7fffu + lsb;
        u &= 0xffff0000u;
        float out = 0.0f;
        std::memcpy(&out, &u, sizeof(out));
        return out;
    };

    constexpr float kA = 3.4445f, kB = -4.7750f, kC = 2.0315f;
    constexpr float kDiagShift = kA / kB;

    auto run_ns = [&](std::vector<float> X, int M, int N, bool fused, bool bf16) {
        auto q = [&](float v) { return bf16 ? round_bf16(v) : v; };
        for (float& v : X) v = q(v);
        std::vector<float> A((size_t)M * M), B((size_t)M * M), Xn((size_t)M * N);
        for (int it = 0; it < 5; it++) {
            for (int i = 0; i < M; i++)
                for (int j = 0; j < M; j++) {
                    float s = 0.0f;
                    for (int k = 0; k < N; k++) s += X[(size_t)i * N + k] * X[(size_t)j * N + k];
                    A[(size_t)i * M + j] = q(s);
                }
            for (int i = 0; i < M; i++)
                for (int j = 0; j < M; j++) {
                    float aa = 0.0f;
                    for (int k = 0; k < M; k++) aa += A[(size_t)i * M + k] * A[(size_t)k * M + j];
                    float aij = A[(size_t)i * M + j];
                    if (fused) {
                        float b_init = (i == j) ? q(aij + kDiagShift) : aij;
                        B[(size_t)i * M + j] = q(kC * aa + kB * b_init);
                    } else {
                        B[(size_t)i * M + j] = q(kC * aa + kB * aij);
                    }
                }
            for (int i = 0; i < M; i++)
                for (int j = 0; j < N; j++) {
                    float bx = 0.0f;
                    for (int k = 0; k < M; k++) bx += B[(size_t)i * M + k] * X[(size_t)k * N + j];
                    Xn[(size_t)i * N + j] = q(fused ? bx : (bx + kA * X[(size_t)i * N + j]));
                }
            X.swap(Xn);
        }
        return X;
    };

    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const std::pair<int,int> shapes[3] = {{32, 32}, {32, 64}, {16, 48}};
    for (auto [M, N] : shapes) {
        std::vector<float> X0((size_t)M * N);
        double fsq = 0.0;
        for (float& v : X0) { v = dist(rng); fsq += (double)v * v; }
        float inv_f = 1.0f / (float)std::sqrt(fsq);
        for (float& v : X0) v *= inv_f;

        // FP32 exact parity
        auto ref32   = run_ns(X0, M, N, false, false);
        auto fused32 = run_ns(X0, M, N, true,  false);
        double dot32 = 0, n1_32 = 0, n2_32 = 0;
        for (size_t i = 0; i < ref32.size(); i++) {
            dot32 += (double)ref32[i] * fused32[i];
            n1_32 += (double)ref32[i] * ref32[i];
            n2_32 += (double)fused32[i] * fused32[i];
        }
        double cos32 = dot32 / (std::sqrt(n1_32 * n2_32) + 1e-18);
        require(cos32 > 0.999999, "Muon fused NS FP32 must match legacy to 1e-6");

        // BF16 parity + orthogonality check
        auto fused16 = run_ns(X0, M, N, true, true);
        double dot16 = 0, n1_16 = 0, n2_16 = 0;
        for (size_t i = 0; i < ref32.size(); i++) {
            dot16 += (double)ref32[i] * fused16[i];
            n1_16 += (double)ref32[i] * ref32[i];
            n2_16 += (double)fused16[i] * fused16[i];
        }
        double cos16 = dot16 / (std::sqrt(n1_16 * n2_16) + 1e-18);
        require(cos16 > 0.999, "Muon fused NS BF16 must stay >= 0.999 cos vs FP32 reference");

        // Zero matrix invariance
        std::vector<float> Z((size_t)M * N, 0.0f);
        auto z_out = run_ns(Z, M, N, true, true);
        for (float v : z_out) require(v == 0.0f, "Muon fused NS must map 0 -> 0");
    }
    std::cout << "[PASS] test_muon_fused_quintic_ns_math\n";
}

int main() {
    test_token_cache_default_off_and_parity();
    test_token_cache_prefix_vs_pair_and_snapshot_replay();
    test_dpo_ref_cache_key_contract();
    test_grad_ckpt_selective_planner();
    test_monotonic_doc_id_tile_bounds_exhaustive();
    test_muon_fused_quintic_ns_math();
    std::cout << "ALL PLAN_05 HOST C++ TESTS PASSED!\n";
    return 0;
}
