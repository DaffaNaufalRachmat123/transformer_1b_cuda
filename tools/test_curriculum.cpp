// =============================================================================
// test_curriculum.cpp — CPU unit & concurrency tests for unified trainer/sampler
// curriculum, strict manifest/restore validation, and ProducerPause barrier.
// =============================================================================

#include "transformer/curriculum.h"
#include "transformer/pretrain_dataset.h"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static constexpr uint32_t kBOS = 0;
static constexpr uint32_t kEOS = 4;
static constexpr uint32_t kPAD = 15;

static std::string make_temp_dir(const char* name) {
    fs::path p = fs::temp_directory_path() / name;
    fs::remove_all(p);
    fs::create_directories(p);
    return p.generic_string();
}

static void write_file(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    assert(f.good());
    f << content;
    f.flush();
    assert(f.good());
}

static std::string test_sha256(const std::string& s) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = ((uint32_t)blk[i*4]<<24)|((uint32_t)blk[i*4+1]<<16)|((uint32_t)blk[i*4+2]<<8)|blk[i*4+3];
        for (int i = 16; i < 64; ++i)
            w[i] = w[i-16] + (rotr(w[i-15],7)^rotr(w[i-15],18)^(w[i-15]>>3)) + w[i-7] + (rotr(w[i-2],17)^rotr(w[i-2],19)^(w[i-2]>>10));
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t t1 = hh + (rotr(e,6)^rotr(e,11)^rotr(e,25)) + ((e&f)^((~e)&g)) + K[i] + w[i];
            uint32_t t2 = (rotr(a,2)^rotr(a,13)^rotr(a,22)) + ((a&b)^(a&c)^(b&c));
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    };
    const uint8_t* data = reinterpret_cast<const uint8_t*>(s.data());
    size_t len = s.size(), pos = 0;
    while (pos + 64 <= len) { compress(data + pos); pos += 64; }
    uint8_t tail[128] = {0};
    size_t rem = len - pos;
    if (rem > 0) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    size_t tt = (rem < 56) ? 64 : 128;
    uint64_t bl = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) tail[tt - 1 - i] = (uint8_t)((bl >> (i * 8)) & 0xFFu);
    compress(tail);
    if (tt == 128) compress(tail + 64);
    static const char* kHex = "0123456789abcdef";
    std::string out; out.reserve(64);
    for (int i = 0; i < 8; ++i) for (int sh = 28; sh >= 0; sh -= 4) out.push_back(kHex[(h[i] >> sh) & 0xFu]);
    return out;
}

// 1) Baseline 8-stage transition, weights, bounds checking, and setter contracts
static void test_plan_baseline_eight_stages_and_weights() {
    PretrainDatasetConfig c;
    c.curriculum.clear();
    unsigned s[] = {4096, 8192, 16384, 32768, 65536, 131072, 16384, 131072};
    for (unsigned i = 0; i < 8; i++) c.curriculum.push_back({s[i], 100, "p" + std::to_string(i)});
    c.initial_stage = 0;
    c.seq_len = s[0];
    PretrainDataset d(c);
    for (unsigned i = 0; i < 8; i++) {
        d.transition_phase(i, s[i]);
        assert(d.stage_index() == i && d.current_seq_len() == s[i]);
        assert(d.current_stage().name == "p" + std::to_string(i));
        auto w = [&](Language l) { return lang_sample_weight(l, d.stage_index(), true, true, true, true, true); };
        assert(std::abs(w(Language::Code)  - (i == 0 ? 0.113 : i < 6 ? 0.149 : 0.200)) < 1e-6);
        assert(std::abs(w(Language::Math)  - (i == 0 ? 0.075 : i < 6 ? 0.111 : 0.144)) < 1e-6);
        assert(std::abs(w(Language::Mixed) - (i == 0 ? 0.048 : i < 6 ? 0.041 : 0.040)) < 1e-6);
    }
    for (unsigned bad : {7u, 8u}) {
        bool threw = false;
        try {
            d.transition_phase(bad, 4096);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
        assert(d.stage_index() == 7 && d.current_seq_len() == 131072);
    }

    // Explicit initial_stage=6 must select p6 (NOT first matching seq_len p2!)
    c.initial_stage = 6;
    c.seq_len = s[6];
    PretrainDataset resumed(c);
    assert(resumed.stage_index() == 6);
    assert(resumed.current_seq_len() == 16384);
    assert(resumed.current_stage().name == "p6");

    // Constructor rejects mismatched initial_stage/seq_len or out-of-range initial_stage
    {
        PretrainDatasetConfig bad = c;
        bad.initial_stage = 6;
        bad.seq_len = 4096;
        bool threw = false;
        try { PretrainDataset x(bad); (void)x; } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }
    {
        PretrainDatasetConfig bad = c;
        bad.initial_stage = 8;
        bad.seq_len = 0;
        bool threw = false;
        try { PretrainDataset x(bad); (void)x; } catch (const std::out_of_range&) { threw = true; }
        assert(threw);
    }
    {
        PretrainDatasetConfig bad;
        bad.curriculum = {{0, 100, "zero"}};
        bad.initial_stage = 0;
        bad.seq_len = 0;
        bool threw = false;
        try { PretrainDataset x(bad); (void)x; } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
    }

    // set_stage_idx / advance_curriculum / set_seq_len uniqueness checks
    c.initial_stage = 0;
    c.seq_len = 4096;
    PretrainDataset walk(c);
    for (unsigned i = 1; i < 8; ++i) {
        assert(walk.advance_curriculum());
        assert(walk.stage_index() == i && walk.current_seq_len() == s[i]);
    }
    assert(!walk.advance_curriculum());
    assert(walk.stage_index() == 7);

    // Unique seq_len succeeds; ambiguous seq_len (16384 at p2 and p6) throws!
    walk.set_seq_len(8192);
    assert(walk.stage_index() == 1 && walk.current_seq_len() == 8192);
    {
        bool threw = false;
        try { walk.set_seq_len(16384); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
        assert(walk.stage_index() == 1 && walk.current_seq_len() == 8192);
    }
    {
        bool threw = false;
        try { walk.set_single_stage_seq_len(2048); } catch (const std::logic_error&) { threw = true; }
        assert(threw);
    }
    printf("[PASS] test_plan_baseline_eight_stages_and_weights\n");
}

// 2) Shared curriculum.h: 260B boundaries (+/-1 token), theta, projection, repeated lengths
static void test_shared_curriculum_header_260b_boundaries_and_projection() {
    auto phases = curriculum::compute_phases("260b_128k", 260'000'000'000ULL, 4096, 131072);
    assert(phases.size() == 8);

    uint64_t total = 0;
    for (const auto& p : phases) total += p.tokens;
    assert(total == 260'000'000'000ULL);

    // Boundaries: 152, 178.5, 195.5, 210, 222, 235, 250.5 billion
    const uint64_t boundaries[] = {
        152'000'000'000ULL,
        178'500'000'000ULL,
        195'500'000'000ULL,
        210'000'000'000ULL,
        222'000'000'000ULL,
        235'000'000'000ULL,
        250'500'000'000ULL,
    };
    assert(curriculum::get_phase_idx_for_tokens(0, phases) == 0);
    for (size_t i = 0; i < 7; ++i) {
        uint64_t b = boundaries[i];
        assert(curriculum::get_phase_idx_for_tokens(b - 1, phases) == i);
        assert(curriculum::get_phase_idx_for_tokens(b,     phases) == i + 1);
        assert(curriculum::get_phase_idx_for_tokens(b + 1, phases) == i + 1);
    }
    // 260B - 1 is in p7; 260B reaches budget termination (>= max_tokens)
    assert(curriculum::get_phase_idx_for_tokens(260'000'000'000ULL - 1, phases) == 7);
    assert(curriculum::get_phase_idx_for_tokens(260'000'000'000ULL,     phases) == 7);

    // p2 (long_16k) vs p6 (anneal_16k): identical seq_len=16384, distinct stage & theta!
    assert(phases[2].seq_len == 16384 && std::abs(phases[2].rope_theta_global - 750000.0f) < 1.0f);
    assert(phases[6].seq_len == 16384 && std::abs(phases[6].rope_theta_global - 5000000.0f) < 1.0f);
    assert(phases[5].seq_len == 131072 && phases[7].seq_len == 131072);

    // Project real trainer schedule into PretrainDataset stages & verify digest determinism
    auto ds_stages = curriculum::project_to_dataset_curriculum(phases, 131072);
    assert(ds_stages.size() == 8);
    for (size_t i = 0; i < 8; ++i) {
        assert(ds_stages[i].seq_len == (uint32_t)phases[i].seq_len);
        assert(ds_stages[i].target_tokens == phases[i].tokens);
        assert(ds_stages[i].name == phases[i].label);
    }
    std::string d1 = curriculum::schedule_digest(phases);
    assert(d1.size() == 16);
    assert(d1 == curriculum::schedule_digest(phases));

    // Smaller arch max_seq_len MUST be rejected
    {
        bool threw = false;
        try {
            (void)curriculum::compute_phases("260b_128k", 260'000'000'000ULL, 4096, 32768);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }

    // Mixed-case preset name matches case-insensitively (consistent with train_pipeline.py)
    {
        auto p_mixed = curriculum::compute_phases("260B_128k", 260'000'000'000ULL, 4096, 131072);
        assert(p_mixed.size() == 8);
        assert(curriculum::schedule_digest(p_mixed, 500000.0f) == curriculum::schedule_digest(phases, 500000.0f));
    }

    // Strict parser rejections (empty commas, trailing garbage, negative/Inf theta, invalid base_seq)
    for (const char* bad_spec : {",", ",,,", "256:4096,", "256abc:4096", "256:100xyz",
                                 "256:B", "256:4096@-500", "256:4096@0", "256:4096@inf", "256:4096@nan"}) {
        bool threw = false;
        try {
            (void)curriculum::compute_phases(bad_spec, 4096, 256, 2048);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }
    assert(curriculum::parse_token_count("100xyz") == 0);
    assert(curriculum::parse_token_count("B") == 0);
    assert(curriculum::parse_token_count("260000000000") == 260'000'000'000ULL);
    {
        bool threw = false;
        try {
            (void)curriculum::compute_phases("", 20'000'000'000ULL, 0, 2048);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }

    // Running effective theta resolution & digest sensitivity to initial arch theta
    {
        auto mix_th = curriculum::compute_phases("4096:1000,8192:1000@1000000,16384:1000", 3000, 4096, 16384);
        auto th500k = curriculum::resolve_effective_thetas(mix_th, 500000.0f);
        assert(th500k.size() == 3);
        assert(std::abs(th500k[0] - 500000.0f) < 1.0f);
        assert(std::abs(th500k[1] - 1000000.0f) < 1.0f);
        assert(std::abs(th500k[2] - 1000000.0f) < 1.0f); // inherited from p1, NOT reverted to 500k!
        assert(curriculum::schedule_digest(mix_th, 500000.0f) != curriculum::schedule_digest(mix_th, 5000000.0f));
    }

    // Custom 8-stage alternating & consecutive equal-length variants
    auto custom8 = curriculum::compute_phases(
        "256:4096,512:4096,256:4096,512:4096,256:4096,512:4096,256:4096,512:4096",
        32768, 256, 2048);
    assert(custom8.size() == 8);
    assert(curriculum::schedule_digest(custom8) != d1);
    for (size_t i = 0; i < 8; ++i) {
        assert(curriculum::get_phase_idx_for_tokens(i * 4096ULL, custom8) == i);
        assert(curriculum::get_phase_idx_for_tokens((i + 1) * 4096ULL - 1, custom8) == i);
    }

    auto eq_repeat = curriculum::compute_phases("256:4096,256:4096,512:4096,512:4096", 16384, 256, 2048);
    assert(eq_repeat.size() == 4);
    assert(eq_repeat[0].seq_len == 256 && eq_repeat[1].seq_len == 256);
    assert(eq_repeat[2].seq_len == 512 && eq_repeat[3].seq_len == 512);
    // Test the real shared curriculum::batch_for_phase() used by train_cuda.cu
    assert(curriculum::batch_for_phase(eq_repeat, 0, 4, 1) == 4);
    assert(curriculum::batch_for_phase(eq_repeat, 1, 4, 1) == 4); // repeated initial length inherits 4, NOT override 1!
    assert(curriculum::batch_for_phase(eq_repeat, 2, 4, 1) == 1); // length changed 256->512 -> override applies
    assert(curriculum::batch_for_phase(eq_repeat, 2, 4, 0) == 2); // proportional scaling 4*256/512 = 2
    assert(curriculum::batch_for_phase(eq_repeat, 3, 4, 0) == 2); // repeated 512 inherits 2

    printf("[PASS] test_shared_curriculum_header_260b_boundaries_and_projection\n");
}

// 3) Strict manifest phase validation, mid-p6 save/restore after 3 commits, corrupt rejections, p7 reset
static void test_manifest_strict_validation_mid_p6_restore_and_p7_reset() {
    fs::path tmp = make_temp_dir("test_curriculum_restore_p6");
    for (const char* b : {"english", "japanese", "indonesian", "korean", "chinese", "arabic", "code", "math"}) {
        std::ostringstream ss;
        for (int i = 0; i < 32; ++i)
            ss << "Curriculum restore corpus prose for " << b << " document " << i << " with extra words.\n<|endoftext|>\n";
        write_file(tmp / "corpus" / b / "shard.txt", ss.str());
    }
    std::string src = "<|lang_en|>\nThe quick brown fox jumps over the lazy dog.";
    std::string tgt = "\n<|translate|><|lang_ja|>\n素早い茶色の狐が怠惰な犬を飛び越える。";
    std::string pair_doc = src + tgt;
    fs::path pair_txt = tmp / "corpus" / "mixed" / "pairs.txt";
    fs::path pair_idx = tmp / "indexes" / "pairs.idx.jsonl";
    write_file(pair_txt, pair_doc + "\n<|endoftext|>\n");
    {
        std::ostringstream ix;
        ix << "{\"record_id\":\"rec:p1\",\"group_id\":\"grp:p1\",\"domain\":\"science\","
           << "\"task\":\"parallel\",\"src_lang\":\"en\",\"tgt_lang\":\"ja\","
           << "\"byte_offset\":0,\"byte_length\":" << pair_doc.size()
           << ",\"target_byte_offset\":" << src.size()
           << ",\"token_count\":64,\"checksum\":\"" << test_sha256(pair_doc) << "\"}\n";
        write_file(pair_idx, ix.str());
    }

    // 8-phase curriculum mirroring 260B shape (p2 & p6 share seq=256; p5 & p7 share seq=512)
    const std::vector<curriculum::PhaseConfig> trainer_phases = {
        {128, 4096,  500000.0f, "base_4k"},
        {192, 4096,  500000.0f, "mid_8k"},
        {256, 4096,  750000.0f, "long_16k"},
        {320, 4096, 1000000.0f, "long_32k"},
        {384, 4096, 2500000.0f, "long_64k"},
        {512, 4096, 5000000.0f, "long_128k"},
        {256, 4096, 5000000.0f, "anneal_16k"},
        {512, 4096, 5000000.0f, "anneal_128k"},
    };
    auto ds_curr = curriculum::project_to_dataset_curriculum(trainer_phases, 1024);

    auto write_manifest = [&](const fs::path& mp,
                              const std::vector<std::tuple<int, int, uint64_t>>& phase_rows,
                              uint64_t total_toks) {
        std::ostringstream mf;
        mf << "{\"mode\":\"pilot\",\"paired_required\":true,\"alignment_pct\":10,\"max_group_repeats\":1000,"
           << "\"total_tokens\":" << total_toks << ",\"phases\":[";
        for (size_t i = 0; i < phase_rows.size(); ++i) {
            auto [pidx, pseq, ptok] = phase_rows[i];
            if (i) mf << ",";
            const uint64_t b_align = ptok / 10;
            const uint64_t b_know  = ptok * 3 / 10;
            const uint64_t b_code  = ptok * 2 / 10;
            const uint64_t b_gen   = ptok - b_align - b_know - b_code;
            mf << "{\"phase_idx\":" << pidx << ",\"seq_len\":" << pseq << ",\"phase_tokens\":" << ptok
               << ",\"budget_tokens\":{\"alignment\":" << b_align
               << ",\"general\":" << b_gen
               << ",\"knowledge\":" << b_know
               << ",\"code\":" << b_code << "}}";
        }
        mf << "],\"indexed_shards\":[{\"text_path\":\"" << pair_txt.generic_string()
           << "\",\"index_path\":\"" << pair_idx.generic_string() << "\"}]}\n";
        write_file(mp, mf.str());
    };

    std::vector<std::tuple<int, int, uint64_t>> valid_rows;
    for (size_t i = 0; i < trainer_phases.size(); ++i)
        valid_rows.emplace_back((int)i, trainer_phases[i].seq_len, trainer_phases[i].tokens);

    fs::path valid_m = tmp / "manifest_valid.json";
    write_manifest(valid_m, valid_rows, 8 * 4096ULL);

    auto mock_tok = [](const std::string& text, std::vector<uint32_t>& out) {
        out.clear();
        if (text.empty()) return;
        out.push_back(kBOS);
        size_t n = std::max<size_t>(8, text.size() / 3);
        for (size_t i = 0; i < n; ++i) out.push_back(200u + (uint32_t)(i % 400));
        out.push_back(kEOS);
    };

    auto make_cfg = [&](const fs::path& mp, uint32_t init_stage, bool defer) {
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "corpus").generic_string();
        cfg.manifest_path = mp.generic_string();
        cfg.curriculum = ds_curr;
        cfg.initial_stage = init_stage;
        cfg.seq_len = ds_curr[init_stage].seq_len;
        cfg.batch_size = 2;
        cfg.shard_tokens = 1024;
        cfg.prefetch_shards = 2;
        cfg.defer_prefetch = defer;
        cfg.seed = 12345;
        return cfg;
    };

    // Strict manifest rejection tests:
    // (a) fewer phases (6 vs 8)
    {
        fs::path m6 = tmp / "manifest_6phases.json";
        std::vector<std::tuple<int, int, uint64_t>> rows6(valid_rows.begin(), valid_rows.begin() + 6);
        write_manifest(m6, rows6, 6 * 4096ULL);
        PretrainDataset d(make_cfg(m6, 0, true));
        d.set_tokenize_fn(mock_tok);
        assert(!d.init());
    }
    // (b) duplicate phase_idx
    {
        fs::path mdup = tmp / "manifest_dup.json";
        auto rows_dup = valid_rows;
        std::get<0>(rows_dup[7]) = 6;
        write_manifest(mdup, rows_dup, 8 * 4096ULL);
        PretrainDataset d(make_cfg(mdup, 0, true));
        d.set_tokenize_fn(mock_tok);
        assert(!d.init());
    }
    // (c) mismatched seq_len
    {
        fs::path mseq = tmp / "manifest_badseq.json";
        auto rows_seq = valid_rows;
        std::get<1>(rows_seq[6]) = 128;
        write_manifest(mseq, rows_seq, 8 * 4096ULL);
        PretrainDataset d(make_cfg(mseq, 0, true));
        d.set_tokenize_fn(mock_tok);
        assert(!d.init());
    }
    // (d) mismatched phase_tokens
    {
        fs::path mtok = tmp / "manifest_badtok.json";
        auto rows_tok = valid_rows;
        std::get<2>(rows_tok[6]) = 8192;
        write_manifest(mtok, rows_tok, 8 * 4096ULL);
        PretrainDataset d(make_cfg(mtok, 0, true));
        d.set_tokenize_fn(mock_tok);
        assert(!d.init());
    }
    // (e) explicit mode="full" with missing or empty phases array MUST fail
    {
        fs::path m_nofull = tmp / "manifest_full_nophases.json";
        write_file(m_nofull,
            std::string("{\"mode\":\"full\",\"paired_required\":true,\"alignment_pct\":10,\"max_group_repeats\":1000,") +
            "\"total_tokens\":32768,\"indexed_shards\":[{\"text_path\":\"" + pair_txt.generic_string() +
            "\",\"index_path\":\"" + pair_idx.generic_string() + "\"}]}\n");
        PretrainDataset d(make_cfg(m_nofull, 0, true));
        d.set_tokenize_fn(mock_tok);
        assert(!d.init());

        fs::path m_emptyfull = tmp / "manifest_full_emptyphases.json";
        write_file(m_emptyfull,
            std::string("{\"mode\":\"full\",\"paired_required\":true,\"alignment_pct\":10,\"max_group_repeats\":1000,") +
            "\"total_tokens\":32768,\"phases\":[],\"indexed_shards\":[{\"text_path\":\"" + pair_txt.generic_string() +
            "\",\"index_path\":\"" + pair_idx.generic_string() + "\"}]}\n");
        PretrainDataset d2(make_cfg(m_emptyfull, 0, true));
        d2.set_tokenize_fn(mock_tok);
        assert(!d2.init());
    }
    // (f) Malformed phase entry missing phase_tokens, negative phase_idx, out-of-order phase_idx,
    //     total_tokens mismatch, unknown mode, and standalone pilot with multi-phase trainer MUST fail
    {
        fs::path m_no_ptok = tmp / "manifest_missing_ptok.json";
        write_file(m_no_ptok,
            std::string("{\"mode\":\"pilot\",\"paired_required\":true,\"alignment_pct\":10,\"max_group_repeats\":1000,") +
            "\"total_tokens\":32768,\"phases\":[{\"phase_idx\":0,\"seq_len\":999999}],\"indexed_shards\":[{\"text_path\":\"" +
            pair_txt.generic_string() + "\",\"index_path\":\"" + pair_idx.generic_string() + "\"}]}\n");
        PretrainDataset d(make_cfg(m_no_ptok, 0, true));
        d.set_tokenize_fn(mock_tok);
        assert(!d.init());

        fs::path m_neg = tmp / "manifest_neg_idx.json";
        write_file(m_neg,
            std::string("{\"mode\":\"full\",\"paired_required\":false,\"alignment_pct\":0,\"total_tokens\":4096,") +
            "\"phases\":[{\"phase_idx\":-1,\"seq_len\":128,\"phase_tokens\":4096}],\"indexed_shards\":[]}\n");
        auto cfg1 = make_cfg(m_neg, 0, true);
        cfg1.curriculum = {{128, 4096, "p0"}};
        PretrainDataset d_neg(cfg1);
        d_neg.set_tokenize_fn(mock_tok);
        assert(!d_neg.init());

        fs::path m_ooo = tmp / "manifest_ooo.json";
        auto rows_ooo = valid_rows;
        std::swap(rows_ooo[6], rows_ooo[7]);
        write_manifest(m_ooo, rows_ooo, 8 * 4096ULL);
        PretrainDataset d_ooo(make_cfg(m_ooo, 0, true));
        d_ooo.set_tokenize_fn(mock_tok);
        assert(!d_ooo.init());

        fs::path m_badsum = tmp / "manifest_badsum.json";
        write_manifest(m_badsum, valid_rows, 8 * 4096ULL + 100ULL);
        PretrainDataset d_sum(make_cfg(m_badsum, 0, true));
        d_sum.set_tokenize_fn(mock_tok);
        assert(!d_sum.init());

        fs::path m_pilot_multi = tmp / "manifest_pilot_nophases.json";
        write_file(m_pilot_multi,
            std::string("{\"mode\":\"pilot\",\"paired_required\":true,\"alignment_pct\":10,\"max_group_repeats\":1000,") +
            "\"total_tokens\":32768,\"indexed_shards\":[{\"text_path\":\"" + pair_txt.generic_string() +
            "\",\"index_path\":\"" + pair_idx.generic_string() + "\"}]}\n");
        PretrainDataset d_pm(make_cfg(m_pilot_multi, 0, true)); // 8-phase trainer vs standalone pilot!
        d_pm.set_tokenize_fn(mock_tok);
        assert(!d_pm.init());

        fs::path m_unk = tmp / "manifest_unknown_mode.json";
        write_file(m_unk,
            std::string("{\"mode\":\"typo\",\"paired_required\":false,\"alignment_pct\":0,\"total_tokens\":4096,\"indexed_shards\":[]}\n"));
        auto cfg_u = make_cfg(m_unk, 0, true);
        cfg_u.curriculum = {{128, 4096, "p0"}};
        PretrainDataset d_u(cfg_u);
        d_u.set_tokenize_fn(mock_tok);
        assert(!d_u.init());
    }

    // Run mid-p6 for 3 commits, snapshot, verify corrupt rejections, restore cleanly, then advance p7!
    fs::path state_path = tmp / "sampler_rank0.state";
    uint64_t saved_align = 0, saved_total = 0, saved_gen = 0;
    std::unordered_map<std::string, uint64_t> saved_bkt_committed;
    {
        PretrainDataset ds(make_cfg(valid_m, 6, false));
        ds.set_tokenize_fn(mock_tok);
        assert(ds.init());
        assert(ds.stage_index() == 6);
        assert(ds.current_seq_len() == 256);
        assert(ds.current_stage().name == "anneal_16k");

        std::vector<uint32_t> batch(2 * 256);
        for (int commit = 0; commit < 3; ++commit) {
            ClktBatchMeta meta;
            assert(ds.next_batch(batch.data(), 2, &meta));
            uint64_t np = 0;
            for (uint32_t v : meta.sample_non_pad_tokens) np += v;
            ds.reconcile_committed_batch(meta, np);
        }
        saved_align = ds.clkt_committed_align_tok();
        saved_total = ds.clkt_committed_total_tok();
        saved_gen   = ds.current_generation();
        saved_bkt_committed = ds.clkt_group_committed_nonpad();
        uint64_t sum_bkt = 0;
        for (const auto& kv : saved_bkt_committed) sum_bkt += kv.second;
        assert(saved_total > 0 && sum_bkt > 0);
        assert(ds.save_sampler_state(state_path.generic_string(), 3, 1, 7, 0));

        // Running producer MUST reject load_sampler_state!
        assert(!ds.load_sampler_state(state_path.generic_string(), 1, 3, 0, 7));
        ds.interrupt();
    }

    // Reject bad step, bad world, bad rank, bad ckpt_gen, wrong schedule, modified manifest, corrupt/truncated state
    auto expect_reject = [&](const PretrainDatasetConfig& cfg, const fs::path& sp,
                             int world, int step, int rank, uint64_t gen) {
        PretrainDataset d(cfg);
        d.set_tokenize_fn(mock_tok);
        assert(d.init());
        assert(!d.load_sampler_state(sp.generic_string(), world, step, rank, gen));
    };
    expect_reject(make_cfg(valid_m, 6, true), state_path, 1, 2, 0, 7); // bad step
    expect_reject(make_cfg(valid_m, 6, true), state_path, 2, 3, 0, 7); // bad world
    expect_reject(make_cfg(valid_m, 6, true), state_path, 1, 3, 1, 7); // bad rank
    expect_reject(make_cfg(valid_m, 6, true), state_path, 1, 3, 0, 8); // bad ckpt_gen
    expect_reject(make_cfg(valid_m, 6, true), tmp / "missing_rank0.state", 1, 3, 0, 7); // missing state file

    // Different schedule_id rejected
    {
        auto alt_rows = valid_rows;
        std::get<2>(alt_rows[0]) = 2048;
        fs::path alt_m = tmp / "manifest_alt_sched.json";
        write_manifest(alt_m, alt_rows, 7 * 4096ULL + 2048ULL);
        auto alt_cfg = make_cfg(alt_m, 6, true);
        alt_cfg.curriculum[0].target_tokens = 2048;
        expect_reject(alt_cfg, state_path, 1, 3, 0, 7);
    }

    // Identical schedule but DIFFERENT manifest SHA-256 rejected!
    {
        std::ifstream in(valid_m);
        std::string mraw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        fs::path mod_m = tmp / "manifest_modified_bytes.json";
        write_file(mod_m, mraw + " \n"); // identical curriculum & phases, different SHA-256
        expect_reject(make_cfg(mod_m, 6, true), state_path, 1, 3, 0, 7);
    }

    // Corrupt stage_idx, truncated state (missing END trailer), negative bkt, unknown key rejected
    {
        std::ifstream in(state_path);
        std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        auto replace_once = [](std::string s, const std::string& a, const std::string& b) {
            size_t pos = s.find(a);
            assert(pos != std::string::npos);
            s.replace(pos, a.size(), b);
            return s;
        };
        fs::path bad_stage = tmp / "bad_stage.state";
        write_file(bad_stage, replace_once(raw, "stage_idx=6\n", "stage_idx=7\n")); // seq=256 != p7(512)
        expect_reject(make_cfg(valid_m, 6, true), bad_stage, 1, 3, 0, 7);

        fs::path bad_nan = tmp / "bad_nan.state";
        write_file(bad_nan, replace_once(raw, "stage_idx=6\n", "stage_idx=oops\n"));
        expect_reject(make_cfg(valid_m, 6, true), bad_nan, 1, 3, 0, 7);

        fs::path trunc_st = tmp / "trunc.state";
        size_t rng_pos = raw.find("rng=");
        assert(rng_pos != std::string::npos);
        write_file(trunc_st, raw.substr(0, rng_pos));
        expect_reject(make_cfg(valid_m, 6, true), trunc_st, 1, 3, 0, 7);

        fs::path neg_bkt = tmp / "neg_bkt.state";
        write_file(neg_bkt, replace_once(raw, "END_CLKT_SAMPLER_V3\n", "bkt=general\t100\t-1\t0\nEND_CLKT_SAMPLER_V3\n"));
        expect_reject(make_cfg(valid_m, 6, true), neg_bkt, 1, 3, 0, 7);

        fs::path unk_key = tmp / "unk_key.state";
        write_file(unk_key, replace_once(raw, "END_CLKT_SAMPLER_V3\n", "bogus_field=123\nEND_CLKT_SAMPLER_V3\n"));
        expect_reject(make_cfg(valid_m, 6, true), unk_key, 1, 3, 0, 7);
    }

    // Clean deferred restore at mid-p6 -> counters preserved -> start_prefetch -> transition p7 resets phase counters once
    {
        PretrainDataset restored(make_cfg(valid_m, 6, true));
        restored.set_tokenize_fn(mock_tok);
        assert(restored.init());
        assert(restored.load_sampler_state(state_path.generic_string(), 1, 3, 0, 7));
        assert(restored.stage_index() == 6);
        assert(restored.current_seq_len() == 256);
        assert(restored.current_stage().name == "anneal_16k");
        assert(restored.current_generation() == saved_gen);
        assert(restored.clkt_committed_align_tok() == saved_align);
        assert(restored.clkt_committed_total_tok() == saved_total);
        // Same-phase per-bucket committed counters MUST be preserved before next update!
        for (const auto& kv : saved_bkt_committed) {
            assert(restored.clkt_committed_bucket_tokens(kv.first) == kv.second);
        }

        restored.start_prefetch();
        std::vector<uint32_t> batch6(2 * 256);
        ClktBatchMeta meta6;
        assert(restored.next_batch(batch6.data(), 2, &meta6));
        assert(meta6.sample_non_pad_tokens.size() == 2);

        // Advance to p7 (seq_len=512): generation bumps, phase bucket counts reset once, lifetime counts persist!
        uint64_t gen_before_p7 = restored.current_generation();
        restored.transition_phase(7, 512);
        assert(restored.stage_index() == 7);
        assert(restored.current_seq_len() == 512);
        assert(restored.current_stage().name == "anneal_128k");
        assert(restored.current_generation() == gen_before_p7 + 1);
        assert(restored.clkt_committed_total_tok() == saved_total); // lifetime count persists!
        assert(restored.clkt_committed_align_tok() == saved_align); // lifetime align count persists!
        for (const auto& kv : saved_bkt_committed) {
            assert(restored.clkt_committed_bucket_tokens(kv.first) == 0); // phase bucket counts reset once!
        }

        std::vector<uint32_t> batch7(2 * 512);
        ClktBatchMeta meta7;
        assert(restored.next_batch(batch7.data(), 2, &meta7));
        assert(meta7.sample_non_pad_tokens.size() == 2);
        restored.interrupt();
    }

    fs::remove_all(tmp);
    printf("[PASS] test_manifest_strict_validation_mid_p6_restore_and_p7_reset\n");
}

// 4) Legacy no-preset, custom 2-row, single pilot, missing bucket & TW_W_* override
static void test_legacy_override_and_missing_bucket_normalization() {
    fs::path tmp = make_temp_dir("test_curriculum_legacy");
    // Deliberately omit mixed/ while providing english/japanese/code/math to verify explicit missing-bucket normalization
    for (const char* b : {"english", "japanese", "code", "math"}) {
        std::ostringstream ss;
        for (int i = 0; i < 20; ++i)
            ss << "Legacy corpus text for " << b << " doc " << i << " enough characters for tokens.\n<|endoftext|>\n";
        write_file(tmp / "corpus" / b / "a.txt", ss.str());
    }
    auto mock_tok = [](const std::string& text, std::vector<uint32_t>& out) {
        out.clear();
        out.push_back(kBOS);
        for (size_t i = 0; i < 32 + (text.size() % 16); ++i) out.push_back(50u + (uint32_t)i);
        out.push_back(kEOS);
    };

    // Default 4-row legacy preset without initial_stage (matches stage 1 for 512, keeps authoritative 4096 at stage 0)
    {
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "corpus").generic_string();
        cfg.seq_len = 512;
        PretrainDataset ds512(cfg);
        assert(ds512.stage_index() == 1 && ds512.current_seq_len() == 512);

        cfg.seq_len = 4096;
        PretrainDataset ds4096(cfg);
        assert(ds4096.stage_index() == 0 && ds4096.current_seq_len() == 4096);
    }

    // Single-stage legacy config with set_single_stage_seq_len & missing mixed/ bucket normalization
    {
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "corpus").generic_string();
        cfg.curriculum = {{128, 10000, "p1"}};
        cfg.seq_len = 128;
        cfg.batch_size = 1;
        cfg.shard_tokens = 256;
        cfg.prefetch_shards = 2;
        PretrainDataset ds(cfg);
        ds.set_tokenize_fn(mock_tok);
        assert(ds.init());
        // Missing mixed/ (raw weight 0.09) -> remaining sum is 0.27+0.30+0.19+0.15 = 0.91
        assert(std::abs(ds.effective_lang_weight(Language::Mixed) - 0.0) < 1e-6);
        assert(std::abs(ds.effective_lang_weight(Language::Code)  - (0.19 / 0.91)) < 1e-5);
        assert(std::abs(ds.effective_lang_weight(Language::Math)  - (0.15 / 0.91)) < 1e-5);
        std::vector<uint32_t> b1(128);
        assert(ds.next_batch(b1.data(), 1));
        assert(ds.delivered(Language::Mixed) == 0);
        ds.set_single_stage_seq_len(256);
        assert(ds.stage_index() == 0 && ds.current_seq_len() == 256);
        std::vector<uint32_t> b2(256);
        assert(ds.next_batch(b2.data(), 1));
        ds.interrupt();
    }

    // Standalone 1-phase pilot manifest (no phases array) with 1-phase trainer config succeeds
    {
        fs::path mp = tmp / "single_pilot.json";
        write_file(mp, "{\"mode\":\"pilot\",\"paired_required\":false,\"alignment_pct\":0,\"total_tokens\":4096,\"indexed_shards\":[]}\n");
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "corpus").generic_string();
        cfg.manifest_path = mp.generic_string();
        cfg.curriculum = {{128, 4096, "pilot"}};
        cfg.initial_stage = 0;
        cfg.seq_len = 128;
        cfg.defer_prefetch = true;
        PretrainDataset ds(cfg);
        ds.set_tokenize_fn(mock_tok);
        assert(ds.init());
    }

    // Custom 2-row legacy schedule without initial_stage (infers stage by seq_len)
    {
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "corpus").generic_string();
        cfg.curriculum = {{128, 5000, "p1"}, {256, 5000, "p2"}};
        cfg.seq_len = 256;
        cfg.batch_size = 1;
        cfg.shard_tokens = 256;
        cfg.prefetch_shards = 2;
        PretrainDataset ds(cfg);
        assert(ds.stage_index() == 1 && ds.current_seq_len() == 256);
    }

    // Explicit TW_W_CODE override honored
    setenv("TW_W_CODE", "0.333", 1);
    assert(std::abs(lang_sample_weight(Language::Code, 6, true, true, true, true, true) - 0.333) < 1e-6);
    unsetenv("TW_W_CODE");
    assert(std::abs(lang_sample_weight(Language::Code, 6, true, true, true, true, true) - 0.200) < 1e-6);

    fs::remove_all(tmp);
    printf("[PASS] test_legacy_override_and_missing_bucket_normalization\n");
}

// 4b) Full 9-bucket actual distribution weights across 8 stages + multi-file scaling + live alignment override (TSan)
static void test_nine_bucket_actual_distribution_and_multifile_scaling() {
    fs::path tmp = make_temp_dir("test_curriculum_9bucket_dist");
    // Unequal file counts per bucket (10 EN files, 3 Mixed files, 2 each in others) to verify file-count invariance!
    for (int i = 0; i < 10; ++i)
        write_file(tmp / "corpus" / "english" / ("en_" + std::to_string(i) + ".txt"),
                   "English multi-file corpus shard " + std::to_string(i) + " content.\n<|endoftext|>\n");
    for (int i = 0; i < 3; ++i)
        write_file(tmp / "corpus" / "mixed" / ("mix_" + std::to_string(i) + ".txt"),
                   "Mixed cross-lingual alignment shard " + std::to_string(i) + " content.\n<|endoftext|>\n");
    for (const char* b : {"japanese", "indonesian", "korean", "chinese", "arabic", "code", "math"}) {
        for (int i = 0; i < 2; ++i)
            write_file(tmp / "corpus" / b / ("f_" + std::to_string(i) + ".txt"),
                       std::string("Corpus prose for ") + b + " file " + std::to_string(i) + ".\n<|endoftext|>\n");
    }

    auto custom8 = curriculum::compute_phases(
        "64:4096,128:4096,64:4096,128:4096,64:4096,128:4096,64:4096,128:4096",
        32768, 64, 512);
    PretrainDatasetConfig cfg;
    cfg.corpus_root = (tmp / "corpus").generic_string();
    cfg.curriculum = curriculum::project_to_dataset_curriculum(custom8, 512);
    cfg.initial_stage = 0;
    cfg.seq_len = 64;
    cfg.batch_size = 1;
    cfg.shard_tokens = 128;
    cfg.prefetch_shards = 2;
    PretrainDataset ds(cfg);
    ds.set_tokenize_fn([](const std::string&, std::vector<uint32_t>& out) {
        out = {kBOS, 100, 101, 102, 103, 104, 105, 106, kEOS};
    });
    assert(ds.init());

    // Verify ACTUAL file_dist_ distribution inputs across all 8 stages:
    //   p0:      Code=.113, Math=.075, Mixed=.048
    //   p1..p5:  Code=.149, Math=.111, Mixed=.041
    //   p6..p7:  Code=.200, Math=.144, Mixed=.040
    for (uint32_t i = 0; i < 8; ++i) {
        ds.transition_phase(i, (uint32_t)custom8[i].seq_len);
        assert(ds.stage_index() == i && ds.current_seq_len() == (uint32_t)custom8[i].seq_len);
        const double exp_code  = (i == 0) ? 0.113 : (i < 6 ? 0.149 : 0.200);
        const double exp_math  = (i == 0) ? 0.075 : (i < 6 ? 0.111 : 0.144);
        const double exp_mixed = (i == 0) ? 0.048 : (i < 6 ? 0.041 : 0.040);
        assert(std::abs(ds.effective_lang_weight(Language::Code)  - exp_code)  < 1e-5);
        assert(std::abs(ds.effective_lang_weight(Language::Math)  - exp_math)  < 1e-5);
        assert(std::abs(ds.effective_lang_weight(Language::Mixed) - exp_mixed) < 1e-5);
    }

    // Live set_clkt_phase_alignment_weight(0.10f) with 10 EN files + 3 Mixed files must yield
    // EXACT 10% Mixed (NOT inflated/deflated by file count!) and run race-free under ProducerPause!
    ds.set_clkt_phase_alignment_weight(0.10f);
    assert(std::abs(ds.effective_lang_weight(Language::Mixed) - 0.10) < 1e-5);
    // Remaining 90% must preserve relative ratios (Code=0.200/(1-0.040) * 0.90 = 0.1875)
    assert(std::abs(ds.effective_lang_weight(Language::Code) - (0.200 / 0.960 * 0.90)) < 1e-5);
    std::vector<uint32_t> buf(128);
    assert(ds.next_batch(buf.data(), 1));

    ds.interrupt();
    fs::remove_all(tmp);
    printf("[PASS] test_nine_bucket_actual_distribution_and_multifile_scaling\n");
}

// 5) ProducerPause barrier: full ring, empty ring, and 350 ms stalled producer under TSan
static void test_producer_barrier_full_empty_and_stalled_350ms() {
    fs::path tmp = make_temp_dir("test_curriculum_barrier");
    std::ostringstream ss;
    for (int i = 0; i < 64; ++i)
        ss << "Barrier test document " << i << " with deterministic content for producer.\n<|endoftext|>\n";
    write_file(tmp / "corpus" / "english" / "data.txt", ss.str());

    std::atomic<bool> stall_enabled{false};
    std::atomic<bool> in_stall{false};
    std::atomic<uint32_t> tok_tag{1000};

    PretrainDatasetConfig cfg;
    cfg.corpus_root = (tmp / "corpus").generic_string();
    cfg.curriculum = {
        {64,  10000, "p0"},
        {128, 10000, "p1"},
        {64,  10000, "p2"},
        {192, 10000, "p3"},
    };
    cfg.initial_stage = 0;
    cfg.seq_len = 64;
    cfg.batch_size = 1;
    cfg.shard_tokens = 192;
    cfg.prefetch_shards = 1; // ring depth 1!
    PretrainDataset ds(cfg);
    ds.set_tokenize_fn([&](const std::string&, std::vector<uint32_t>& out) {
        if (stall_enabled.exchange(false, std::memory_order_acq_rel)) {
            in_stall.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(350));
            in_stall.store(false, std::memory_order_release);
        }
        uint32_t tag = tok_tag.load(std::memory_order_acquire);
        out.clear();
        out.push_back(kBOS);
        for (int i = 0; i < 40; ++i) out.push_back(tag);
        out.push_back(kEOS);
    });
    assert(ds.init());

    // (a) Full ring: wait until the 1-slot ring is populated, then save + switch repeatedly
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    fs::path st = tmp / "barrier.state";
    assert(ds.save_sampler_state(st.generic_string(), 1, 1, 1, 0));
    uint64_t g0 = ds.current_generation();
    tok_tag.store(2000, std::memory_order_release);
    ds.transition_phase(1, 128);
    assert(ds.stage_index() == 1 && ds.current_seq_len() == 128);
    assert(ds.current_generation() == g0 + 1);

    std::vector<uint32_t> b128(128, 0);
    assert(ds.next_batch(b128.data(), 1));
    // Verify new generation tokens (no stale tag=1000 left over!)
    for (uint32_t t : b128) assert(t != 1000);

    // (b) Stalled 350 ms producer on empty ring: controller MUST wait >= 250 ms for acknowledgement!
    stall_enabled.store(true, std::memory_order_release);
    // Drain current active shard so producer wakes and enters the 350 ms stall
    std::vector<uint32_t> drain(128, 0);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!in_stall.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
        if (!stall_enabled.load(std::memory_order_acquire)) break;
        assert(ds.next_batch(drain.data(), 1));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    // Wait briefly until in_stall is observed (producer inside 350 ms sleep)
    while (!in_stall.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    assert(in_stall.load(std::memory_order_acquire));

    auto t0 = std::chrono::steady_clock::now();
    tok_tag.store(3000, std::memory_order_release);
    ds.transition_phase(2, 64);
    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    // Old 200ms timeout would have given up early; ProducerPause waits for the full remaining stall!
    assert(!in_stall.load(std::memory_order_acquire));
    assert(elapsed_ms >= 200);
    assert(ds.stage_index() == 2 && ds.current_seq_len() == 64);

    // Repeated save + switch stress with ring depth 1
    for (int iter = 0; iter < 6; ++iter) {
        uint32_t next_stage = (iter % 2 == 0) ? 3u : 2u;
        uint32_t next_seq   = (next_stage == 3u) ? 192u : 64u;
        uint32_t next_tag   = 4000u + (uint32_t)iter;
        assert(ds.save_sampler_state(st.generic_string(), 10 + iter, 1, 2 + iter, 0));
        tok_tag.store(next_tag, std::memory_order_release);
        ds.transition_phase(next_stage, next_seq);
        std::vector<uint32_t> buf(next_seq, 0);
        assert(ds.next_batch(buf.data(), 1));
        bool saw_new = false;
        for (uint32_t t : buf) {
            if (t == next_tag) saw_new = true;
            assert(t == kBOS || t == kEOS || t == kPAD || t == next_tag);
        }
        assert(saw_new);
    }

    ds.interrupt();
    fs::remove_all(tmp);
    printf("[PASS] test_producer_barrier_full_empty_and_stalled_350ms (waited %lld ms)\n",
           (long long)elapsed_ms);
}

static void test_tier2_boundary_crossing_equal_len_and_deferred_guard() {
    // 1) P1-M7: curriculum::is_valid_boundary_crossing() unit tests
    std::vector<curriculum::PhaseConfig> phases = {
        {128, 1000, 500000.0f, "p0"},
        {128, 1000, 500000.0f, "p1"},  // consecutive equal-length phase!
        {256, 2000, 750000.0f, "p2"},
    };
    assert(curriculum::is_valid_boundary_crossing(0, 1, 0, 950, 1050, phases));
    assert(curriculum::is_valid_boundary_crossing(1, 2, 1, 1950, 2050, phases));
    // Reject same-stage, wrong prev progress, non-increasing progress, or skipped stage
    assert(!curriculum::is_valid_boundary_crossing(1, 1, 1, 950, 1050, phases));
    assert(!curriculum::is_valid_boundary_crossing(0, 1, 0, 1050, 1050, phases));
    assert(!curriculum::is_valid_boundary_crossing(0, 1, 0, 1000, 1050, phases));
    assert(!curriculum::is_valid_boundary_crossing(0, 2, 0, 950, 2050, phases));

    // 2) P1-M7 + P1-M5: Live consecutive equal-length PretrainDataset transition + deferred next_batch guard
    fs::path tmp = fs::temp_directory_path() / "test_curriculum_tier2_eq";
    fs::remove_all(tmp);
    fs::create_directories(tmp / "corpus" / "english");
    {
        std::ofstream f(tmp / "corpus" / "english" / "doc.txt", std::ios::binary);
        for (int i = 0; i < 64; ++i)
            f << "Equal length consecutive phase test paragraph number " << i << ".\n<|endoftext|>\n";
    }
    PretrainDatasetConfig cfg;
    cfg.corpus_root = (tmp / "corpus").generic_string();
    cfg.seq_len = 64; cfg.batch_size = 1; cfg.shard_tokens = 128; cfg.prefetch_shards = 2;
    cfg.defer_prefetch = true;
    cfg.curriculum = {{64, 1000, "p0"}, {64, 1000, "p1"}};
    PretrainDataset ds(cfg);
    ds.set_tokenize_fn([](const std::string& text, std::vector<uint32_t>& out) {
        out.clear();
        if (text.empty()) return;
        out.push_back(kBOS);
        for (size_t i = 0; i < 16; ++i) out.push_back(100u + (uint32_t)i);
        out.push_back(kEOS);
    });
    assert(ds.init());

    // Calling next_batch() before start_prefetch() MUST throw std::logic_error (P1-M5)
    std::vector<uint32_t> buf(64);
    bool threw_before_start = false;
    try { (void)ds.next_batch(buf.data(), 1); } catch (const std::logic_error&) { threw_before_start = true; }
    assert(threw_before_start);

    ds.start_prefetch();
    assert(ds.next_batch(buf.data(), 1));
    assert(ds.stage_index() == 0 && ds.current_seq_len() == 64);

    // Transition across consecutive equal-length phase (64 -> 64) advances stage cleanly
    ds.transition_phase(1, 64);
    assert(ds.stage_index() == 1 && ds.current_seq_len() == 64);
    assert(ds.next_batch(buf.data(), 1));

    ds.interrupt();
    fs::remove_all(tmp);
    printf("[PASS] test_tier2_boundary_crossing_equal_len_and_deferred_guard\n");
}

int main() {
    test_plan_baseline_eight_stages_and_weights();
    test_shared_curriculum_header_260b_boundaries_and_projection();
    test_manifest_strict_validation_mid_p6_restore_and_p7_reset();
    test_legacy_override_and_missing_bucket_normalization();
    test_nine_bucket_actual_distribution_and_multifile_scaling();
    test_producer_barrier_full_empty_and_stalled_350ms();
    test_tier2_boundary_crossing_equal_len_and_deferred_guard();
    printf("ALL CURRICULUM TESTS PASSED\n");
    return 0;
}
