// =============================================================================
// test_clkt_packer.cpp — Standalone C++ verification for CLKT pair-preserving
// TokenPacker, indexed shard loading (>8192B), SHA-256 tamper rejection (BUG-05),
// paired_required guard (BUG-04), 5D quota reconciliation (BUG-08),
// doc_id/pos_id/mask invariants, and atomic sampler resume (BUG-10).
//
// Build & run:
//   cmake --build build --target dataset_check test_clkt_packer
//   ./build/test_clkt_packer
// =============================================================================

#include "transformer/pretrain_dataset.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

static constexpr uint32_t kBOS = 0;
static constexpr uint32_t kEOS = 4;
static constexpr uint32_t kPAD = 15;

// Local SHA-256 helper for building valid test fixtures matching Python hashlib.sha256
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

static void verify_doc_mask_for_sequence(
    const std::vector<uint32_t>& seq,
    const std::vector<PairSpan>& spans
) {
    const size_t S = seq.size();
    std::vector<int> doc_ids(S, 0), pos_ids(S, 0);
    std::vector<float> mask(S, 0.0f);

    int cur_doc = 0, cur_pos = 0;
    for (size_t s = 0; s < S; ++s) {
        const uint32_t cur = seq[s];
        if (s > 0) {
            const uint32_t prev = seq[s - 1];
            const bool new_doc = (cur == kBOS) || (prev == kEOS && cur != kEOS);
            if (new_doc) { cur_doc++; cur_pos = 0; }
            else { cur_pos++; }
        }
        doc_ids[s] = cur_doc;
        pos_ids[s] = cur_pos;
    }
    for (size_t s = 0; s + 1 < S; ++s) {
        bool same_doc = (doc_ids[s] == doc_ids[s + 1]);
        if (same_doc && seq[s] != kPAD && seq[s + 1] != kPAD) mask[s] = 1.0f;
    }

    for (const auto& sp : spans) {
        assert(sp.begin < sp.target_begin && sp.target_begin < sp.end && sp.end <= S);
        assert(doc_ids[sp.begin] == doc_ids[sp.end - 1]);
        for (uint32_t p = sp.begin + 1; p < sp.end; ++p) assert(pos_ids[p] == pos_ids[p - 1] + 1);
        assert(mask[sp.target_begin - 1] == 1.0f);
        if (sp.end < S) assert(mask[sp.end - 1] == 0.0f);
    }
    for (size_t s = 0; s + 1 < S; ++s) {
        if (seq[s] == kPAD || seq[s + 1] == kPAD) assert(mask[s] == 0.0f);
    }
}

static void test_packer_boundary_3900_plus_300() {
    TokenPacker packer(4096, kBOS);
    std::vector<uint32_t> filler1(3900, 100);
    filler1.front() = kBOS; filler1.back() = kEOS;
    packer.feed(filler1);
    assert(packer.buffered() == 3900);

    std::vector<uint32_t> pair(300, 200);
    pair.front() = kBOS; pair.back() = kEOS;
    PairSpan tpl; tpl.record_id = "rec:pair300"; tpl.target_begin = 150;
    assert(packer.try_feed_pair(pair, tpl) == PairFit::NeedFiller);
    assert(packer.buffered() == 3900);

    std::vector<uint32_t> filler2(196, 101);
    filler2.front() = kBOS; filler2.back() = kEOS;
    packer.feed(filler2);
    assert(packer.has_sequence());

    std::vector<uint32_t> seq1(4096), seq2(4096);
    std::vector<PairSpan> spans1, spans2;
    assert(packer.pop_sequence(seq1.data(), &spans1));
    assert(spans1.empty() && packer.buffered() == 0);

    assert(packer.try_feed_pair(pair, tpl) == PairFit::Added);
    std::vector<uint32_t> pair2(200, 300);
    pair2.front() = kBOS; pair2.back() = kEOS;
    PairSpan tpl2; tpl2.record_id = "rec:pair200"; tpl2.target_begin = 90;
    assert(packer.try_feed_pair(pair2, tpl2) == PairFit::Added);
    packer.feed_filler_pad(4096 - 500, kPAD);
    assert(packer.pop_sequence(seq2.data(), &spans2));
    assert(spans2.size() == 2);
    verify_doc_mask_for_sequence(seq2, spans2);
    printf("[PASS] test_packer_boundary_3900_plus_300\n");
}

static void test_packer_exact_4096_4097_and_empty() {
    TokenPacker packer(4096, kBOS);
    std::vector<uint32_t> empty_v;
    assert(packer.try_feed_pair(empty_v) == PairFit::TooLong);
    std::vector<uint32_t> too_long(4097, 50);
    assert(packer.try_feed_pair(too_long) == PairFit::TooLong);
    assert(packer.buffered() == 0);

    std::vector<uint32_t> exact(4096, 55);
    exact.front() = kBOS; exact.back() = kEOS;
    PairSpan tpl; tpl.record_id = "rec:exact4096"; tpl.target_begin = 2048;
    assert(packer.try_feed_pair(exact, tpl) == PairFit::Added);
    std::vector<uint32_t> out(4096);
    std::vector<PairSpan> spans;
    assert(packer.pop_sequence(out.data(), &spans));
    assert(spans.size() == 1 && spans[0].begin == 0 && spans[0].end == 4096);
    verify_doc_mask_for_sequence(out, spans);
    printf("[PASS] test_packer_exact_4096_4097_and_empty\n");
}

static void test_indexed_shard_checksum_paired_guard_and_resume() {
    fs::path tmp = fs::temp_directory_path() / "clkt_packer_test_dir";
    fs::remove_all(tmp);
    fs::create_directories(tmp / "corpus" / "mixed");
    fs::create_directories(tmp / "indexes");

    std::string src_part = "<|lang_en|>\n";
    for (int i = 0; i < 400; ++i) src_part += "abcdefghij ";
    std::string tgt_part = "\n<|translate|><|lang_ja|>\n";
    for (int i = 0; i < 400; ++i) tgt_part += "日本語テスト ";
    std::string full_doc = src_part + tgt_part;
    assert(full_doc.size() > 9000);
    std::string valid_sha = test_sha256(full_doc);

    fs::path shard_txt = tmp / "corpus" / "mixed" / "pair_big.txt";
    fs::path shard_idx = tmp / "indexes" / "pair_big.idx.jsonl";
    fs::path manifest  = tmp / "manifest.json";
    {
        std::ofstream tf(shard_txt, std::ios::binary);
        tf << full_doc << "\n<|endoftext|>\n";
    }
    {
        std::ofstream idxf(shard_idx);
        idxf << "{\"record_id\":\"rec:big9k\",\"group_id\":\"grp:big\",\"domain\":\"science\","
             << "\"task\":\"parallel\",\"src_lang\":\"en\",\"tgt_lang\":\"ja\","
             << "\"byte_offset\":0,\"byte_length\":" << full_doc.size()
             << ",\"target_byte_offset\":" << src_part.size()
             << ",\"token_count\":900,\"checksum\":\"" << valid_sha << "\"}\n";
    }
    {
        std::ofstream mf(manifest);
        mf << "{\"paired_required\":true,\"alignment_pct\":10,\"max_group_repeats\":100,"
           << "\"total_tokens\":100000,\"indexed_shards\":[{\"text_path\":\"" << shard_txt.generic_string()
           << "\",\"index_path\":\"" << shard_idx.generic_string() << "\"}]}\n";
    }

    auto mock_tok = [](const std::string& text, std::vector<uint32_t>& out) {
        out.clear();
        out.push_back(kBOS);
        size_t n = std::max<size_t>(2, text.size() / 20);
        for (size_t i = 0; i < n; ++i) out.push_back(100u + (uint32_t)(i % 500));
        out.push_back(kEOS);
    };

    // 1) Valid SHA-256 passes init(), emits intact spans, reconciles 5D quotas, and saves/loads state
    {
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "corpus").generic_string();
        cfg.manifest_path = manifest.generic_string();
        cfg.seq_len = 1024; cfg.batch_size = 2; cfg.shard_tokens = 4096;
        cfg.prefetch_shards = 4; cfg.max_doc_bytes = 8192;
        cfg.curriculum = {{1024, 10000, "p0"}, {1024, 10000, "p1"}};
        PretrainDataset ds(cfg);
        ds.set_tokenize_fn(mock_tok);
        assert(ds.init());
        assert(ds.clkt_checksum_failures() == 0);

        std::vector<uint32_t> batch(2 * 1024);
        ClktBatchMeta meta;
        assert(ds.next_batch(batch.data(), 2, &meta));
        assert(meta.pairs_complete >= 2);
        ds.reconcile_committed_batch(meta, 2 * 1024);
        assert(ds.clkt_committed_align_tok() > 0);
        for (size_t b = 0; b < 2; ++b) {
            std::vector<uint32_t> seq(batch.begin() + b * 1024, batch.begin() + (b + 1) * 1024);
            verify_doc_mask_for_sequence(seq, meta.sample_spans[b]);
        }

        // BUG-10: save state at step=10; running producer rejects load, fresh deferred objects validate step
        fs::path st = tmp / "sampler_rank0.state";
        assert(ds.save_sampler_state(st.generic_string(), 10, 1, 1, 0));
        assert(!ds.load_sampler_state(st.generic_string(), 1, 10, 0, 1)); // running producer rejected
        ds.interrupt();

        PretrainDatasetConfig cfg_res = cfg;
        cfg_res.defer_prefetch = true;
        {
            PretrainDataset ds_bad_step(cfg_res);
            ds_bad_step.set_tokenize_fn(mock_tok);
            assert(ds_bad_step.init());
            assert(!ds_bad_step.load_sampler_state(st.generic_string(), 1, 9, 0, 1));
        }
        {
            PretrainDataset ds_ok(cfg_res);
            ds_ok.set_tokenize_fn(mock_tok);
            assert(ds_ok.init());
            assert(ds_ok.load_sampler_state(st.generic_string(), 1, 10, 0, 1));
            ds_ok.start_prefetch();
            ds_ok.transition_phase(1, 1024);
            assert(ds_ok.next_batch(batch.data(), 2, &meta));
            ds_ok.interrupt();
        }
    }

    // 2) BUG-05: Flip ONE single byte keeping IDENTICAL file size -> MUST reject before any batch leaves!
    {
        std::string tampered = full_doc;
        tampered[20] = (tampered[20] == 'a') ? 'z' : 'a';
        assert(tampered.size() == full_doc.size());
        {
            std::ofstream tf(shard_txt, std::ios::binary | std::ios::trunc);
            tf << tampered << "\n<|endoftext|>\n";
        }
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "corpus").generic_string();
        cfg.manifest_path = manifest.generic_string();
        cfg.seq_len = 1024; cfg.batch_size = 2; cfg.shard_tokens = 4096;
        cfg.curriculum = {{1024, 10000, "p0"}};
        PretrainDataset ds_bad(cfg);
        ds_bad.set_tokenize_fn(mock_tok);
        assert(!ds_bad.init());
        assert(ds_bad.clkt_checksum_failures() >= 1);
    }

    // 3) BUG-04: paired_required=true with empty indexed_shards MUST fail init()!
    {
        fs::path empty_m = tmp / "empty_paired.json";
        {
            std::ofstream mf(empty_m);
            mf << "{\"paired_required\":true,\"alignment_pct\":10,\"indexed_shards\":[]}\n";
        }
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "corpus").generic_string();
        cfg.manifest_path = empty_m.generic_string();
        cfg.seq_len = 1024; cfg.batch_size = 2; cfg.curriculum = {{1024, 10000, "p0"}};
        PretrainDataset ds_empty(cfg);
        ds_empty.set_tokenize_fn(mock_tok);
        assert(!ds_empty.init());
    }

    fs::remove_all(tmp);
    printf("[PASS] test_indexed_shard_checksum_paired_guard_and_resume (BUG-04/05/08/10)\n");
}

static void test_bug14_15_16_19_22_loader_invariants() {
    fs::path tmp = fs::temp_directory_path() / "clkt_bug14_22_test_dir";
    fs::remove_all(tmp);

    auto mock_tok = [](const std::string& text, std::vector<uint32_t>& out) {
        out.clear();
        if (text.empty()) return;
        out.push_back(kBOS);
        size_t n = std::max<size_t>(4, text.size() / 4);
        for (size_t i = 0; i < n; ++i) out.push_back(100u + (uint32_t)(i % 500));
        out.push_back(kEOS);
    };

    // 1) BUG-14: Short file (< seq_len) flushes tail with masked PAD instead of hanging forever
    {
        fs::create_directories(tmp / "short" / "english");
        std::ofstream f(tmp / "short" / "english" / "tiny.txt");
        f << "Short single document.\n<|endoftext|>\n";
        f.close();
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "short").generic_string();
        cfg.seq_len = 512; cfg.batch_size = 1; cfg.shard_tokens = 512; cfg.prefetch_shards = 2;
        cfg.curriculum = {{512, 1024, "p0"}};
        PretrainDataset ds(cfg);
        ds.set_tokenize_fn(mock_tok);
        assert(ds.init());
        std::vector<uint32_t> batch(512);
        assert(ds.next_batch(batch.data(), 1));
        assert(!ds.has_fatal_error());
        bool has_pad = false;
        for (uint32_t t : batch) if (t == kPAD) has_pad = true;
        assert(has_pad);
        ds.interrupt();
    }

    // 2) BUG-14: Unplayable empty-tokenizing input stops cleanly with finite fatal error (no hang!)
    {
        fs::create_directories(tmp / "unplayable" / "english");
        std::ofstream f(tmp / "unplayable" / "english" / "bad.txt");
        f << "ignored\n<|endoftext|>\n";
        f.close();
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "unplayable").generic_string();
        cfg.seq_len = 256; cfg.batch_size = 1; cfg.shard_tokens = 256; cfg.prefetch_shards = 2;
        cfg.curriculum = {{256, 1024, "p0"}};
        PretrainDataset ds(cfg);
        ds.set_tokenize_fn([](const std::string&, std::vector<uint32_t>& out){ out.clear(); });
        assert(ds.init());
        std::vector<uint32_t> batch(256);
        assert(!ds.next_batch(batch.data(), 1));
        assert(ds.has_fatal_error());
    }

    // 3) BUG-15 / BUG-16 / BUG-19 / BUG-22: 6-language prose corpus + locked fact_shards + pilot vs full capacity
    {
        fs::path root6 = tmp / "sixlang";
        for (const char* b : {"english", "japanese", "indonesian", "korean", "chinese", "arabic"}) {
            fs::create_directories(root6 / "corpus" / b);
            std::ofstream ff(root6 / "corpus" / b / "general_filler.txt");
            for (int i = 0; i < 16; ++i) ff << "Independent general prose paragraph " << b << " " << i << ".\n<|endoftext|>\n";
        }
        fs::create_directories(root6 / "corpus" / "facts" / "english");
        fs::create_directories(root6 / "corpus" / "mixed");
        fs::create_directories(root6 / "indexes");

        std::string fact_doc = "The archive of Neral-47 opened in 2143.";
        fs::path fact_txt = root6 / "corpus" / "facts" / "english" / "source.txt";
        fs::path fact_idx = root6 / "indexes" / "fact_shard_en.idx.jsonl";
        { std::ofstream tf(fact_txt, std::ios::binary); tf << fact_doc << "\n<|endoftext|>\n"; }
        {
            std::ofstream xf(fact_idx);
            xf << "{\"record_id\":\"rec:f1\",\"group_id\":\"ent:neral47\",\"fact_id\":\"sf-001\","
               << "\"domain\":\"fiction\",\"task\":\"source_only\",\"src_lang\":\"en\",\"tgt_lang\":\"\","
               << "\"byte_offset\":0,\"byte_length\":" << fact_doc.size()
               << ",\"target_byte_offset\":0,\"token_count\":16,\"checksum\":\"" << test_sha256(fact_doc) << "\"}\n";
        }

        std::string src_p = "<|lang_en|>\nWater boils at 100 C.";
        std::string tgt_p = "\n<|translate|><|lang_ja|>\n水は100度で沸騰します。";
        std::string pair_doc = src_p + tgt_p;
        fs::path pair_txt = root6 / "corpus" / "mixed" / "pairs.txt";
        fs::path pair_idx = root6 / "indexes" / "pairs.idx.jsonl";
        { std::ofstream tf(pair_txt, std::ios::binary); tf << pair_doc << "\n<|endoftext|>\n"; }
        {
            std::ofstream xf(pair_idx);
            xf << "{\"record_id\":\"rec:p1\",\"group_id\":\"grp:p1\",\"domain\":\"science\","
               << "\"task\":\"parallel\",\"src_lang\":\"en\",\"tgt_lang\":\"ja\","
               << "\"byte_offset\":0,\"byte_length\":" << pair_doc.size()
               << ",\"target_byte_offset\":" << src_p.size()
               << ",\"token_count\":32,\"checksum\":\"" << test_sha256(pair_doc) << "\"}\n";
        }

        // BUG-16: "full" production mode MUST REJECT insufficient capacity (32 * 4 = 128 < 50000)!
        fs::path m_full_bad = root6 / "manifest_full_bad.json";
        {
            std::ofstream mf(m_full_bad);
            mf << "{\"mode\":\"full\",\"paired_required\":true,\"alignment_pct\":10,\"max_group_repeats\":4,"
               << "\"total_tokens\":500000,\"phases\":[{\"phase_idx\":0,\"seq_len\":256,\"phase_tokens\":500000,"
               << "\"budget_tokens\":{\"alignment\":50000,\"general\":450000}}],"
               << "\"indexed_shards\":[{\"text_path\":\"" << pair_txt.generic_string()
               << "\",\"index_path\":\"" << pair_idx.generic_string() << "\"}]}\n";
        }
        {
            PretrainDatasetConfig cfg;
            cfg.corpus_root = (root6 / "corpus").generic_string();
            cfg.manifest_path = m_full_bad.generic_string();
            cfg.seq_len = 256; cfg.batch_size = 1; cfg.curriculum = {{256, 500000, "p0"}};
            PretrainDataset ds_full(cfg);
            ds_full.set_tokenize_fn(mock_tok);
            assert(!ds_full.init());
        }

        // BUG-15 / BUG-16 / BUG-19: "pilot" mode initializes Mixed + locked fact_shards from batch 0
        // without needing transition_phase(), and tracks committed per-fact exposures!
        fs::path m_pilot = root6 / "manifest_pilot.json";
        {
            std::ofstream mf(m_pilot);
            mf << "{\"mode\":\"pilot\",\"paired_required\":true,\"alignment_pct\":10,\"fact_budget_pct\":20,"
               << "\"fact_max_repeats\":4,\"max_group_repeats\":4,\"total_tokens\":50000,"
               << "\"fact_shards\":[{\"text_path\":\"" << fact_txt.generic_string()
               << "\",\"index_path\":\"" << fact_idx.generic_string() << "\"}],"
               << "\"indexed_shards\":[{\"text_path\":\"" << pair_txt.generic_string()
               << "\",\"index_path\":\"" << pair_idx.generic_string() << "\"}]}\n";
        }
        {
            PretrainDatasetConfig cfg;
            cfg.corpus_root = (root6 / "corpus").generic_string();
            cfg.manifest_path = m_pilot.generic_string();
            cfg.seq_len = 256; cfg.batch_size = 2; cfg.shard_tokens = 256; cfg.prefetch_shards = 4;
            cfg.curriculum = {{256, 50000, "p0"}};
            PretrainDataset ds_p(cfg);
            ds_p.set_tokenize_fn(mock_tok);
            assert(ds_p.init());
            assert(ds_p.clkt_is_pilot_mode());
            std::vector<uint32_t> batch(2 * 256);
            ClktBatchMeta meta;
            for (int step = 0; step < 12; ++step) {
                assert(ds_p.next_batch(batch.data(), 2, &meta));
                uint64_t np = 0;
                for (uint32_t v : meta.sample_non_pad_tokens) np += v;
                // Only reconcile committed steps (simulating skipped step on step==3!)
                if (step != 3) ds_p.reconcile_committed_batch(meta, np);
            }
            assert(ds_p.clkt_committed_align_tok() > 0);
            assert(ds_p.clkt_committed_total_fact_exposures() > 0);
            assert(ds_p.clkt_committed_fact_exposures("sf-001") <= 4);
            ds_p.interrupt();
        }

        // BUG-19: Exact fact-exposure parity between 5% alignment (Arm C) and 10% alignment (Arm D) with identical seed!
        fs::path m_arm_c = root6 / "manifest_arm_c.json";
        fs::path m_arm_d = root6 / "manifest_arm_d.json";
        auto write_arm_m = [&](const fs::path& mp, int apct) {
            std::ofstream mf(mp);
            int gpct = 100 - 10 - apct;
            mf << "{\"mode\":\"pilot\",\"paired_required\":true,\"alignment_pct\":" << apct
               << ",\"fact_budget_pct\":10,\"fact_max_repeats\":8,\"max_group_repeats\":4,\"total_tokens\":50000,"
               << "\"phases\":[{\"phase_idx\":0,\"seq_len\":256,\"phase_tokens\":50000,"
               << "\"budget_tokens\":{\"facts\":5000,\"alignment\":" << (500 * apct)
               << ",\"general\":" << (500 * gpct) << ",\"knowledge\":0,\"code\":0}}],"
               << "\"fact_shards\":[{\"text_path\":\"" << fact_txt.generic_string()
               << "\",\"index_path\":\"" << fact_idx.generic_string() << "\"}],"
               << "\"indexed_shards\":[{\"text_path\":\"" << pair_txt.generic_string()
               << "\",\"index_path\":\"" << pair_idx.generic_string() << "\"}]}\n";
        };
        write_arm_m(m_arm_c, 5);
        write_arm_m(m_arm_d, 10);
        auto run_arm = [&](const fs::path& mp) -> std::pair<uint64_t, uint64_t> {
            PretrainDatasetConfig cfg;
            cfg.corpus_root = (root6 / "corpus").generic_string();
            cfg.manifest_path = mp.generic_string();
            cfg.seed = 42; cfg.seq_len = 256; cfg.batch_size = 2; cfg.shard_tokens = 256; cfg.prefetch_shards = 4;
            cfg.curriculum = {{256, 50000, "p0"}};
            PretrainDataset ds(cfg);
            ds.set_tokenize_fn(mock_tok);
            assert(ds.init());
            std::vector<uint32_t> batch(2 * 256);
            ClktBatchMeta meta;
            for (int step = 0; step < 20; ++step) {
                assert(ds.next_batch(batch.data(), 2, &meta));
                uint64_t np = 0;
                for (uint32_t v : meta.sample_non_pad_tokens) np += v;
                ds.reconcile_committed_batch(meta, np);
            }
            uint64_t fexp = ds.clkt_committed_total_fact_exposures();
            uint64_t atok = ds.clkt_committed_align_tok();
            ds.interrupt();
            return {fexp, atok};
        };
        auto [f_c, a_c] = run_arm(m_arm_c);
        auto [f_d, a_d] = run_arm(m_arm_d);
        assert(f_c > 0 && f_c == f_d);
        assert(a_d > a_c);
    }

    fs::remove_all(tmp);
    printf("[PASS] test_bug14_15_16_19_22_loader_invariants\n");
}

static void test_v2_multiparaphrase_and_warmstart_mixed() {
    fs::path tmp = fs::temp_directory_path() / "clkt_v2_audit_test_dir";
    fs::remove_all(tmp);
    for (const char* b : {"english", "japanese", "indonesian", "korean", "chinese", "arabic"}) {
        fs::create_directories(tmp / "corpus" / b);
        std::ofstream ff(tmp / "corpus" / b / "prose.txt");
        for (int i = 0; i < 8; ++i) ff << "Clean prose paragraph " << b << " " << i << ".\n<|endoftext|>\n";
    }
    fs::create_directories(tmp / "corpus" / "mixed");
    {
        std::ofstream mf(tmp / "corpus" / "mixed" / "entity_aliases_only.txt");
        for (int i = 0; i < 20; ++i) mf << "Kevor-10" << i << " = ケヴオル10" << i << "\n<|endoftext|>\n";
    }
    fs::create_directories(tmp / "corpus" / "facts" / "english");
    fs::create_directories(tmp / "indexes");

    auto mock_tok = [](const std::string& text, std::vector<uint32_t>& out) {
        out.clear();
        if (text.empty()) return;
        out.push_back(kBOS);
        size_t n = std::max<size_t>(4, text.size() / 4);
        for (size_t i = 0; i < n; ++i) out.push_back(100u + (uint32_t)(i % 500));
        out.push_back(kEOS);
    };

    // 1) Verify TW_W_MIXED works in 6-language prose Warm-Start (without code/ or math/)
    {
#ifdef _WIN32
        _putenv_s("TW_W_MIXED", "1.0");
#else
        setenv("TW_W_MIXED", "1.0", 1);
#endif
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "corpus").generic_string();
        cfg.seq_len = 256; cfg.batch_size = 2; cfg.shard_tokens = 256; cfg.prefetch_shards = 4;
        cfg.curriculum = {{256, 10000, "p0"}};
        PretrainDataset ds(cfg);
        ds.set_tokenize_fn(mock_tok);
        assert(ds.init());
        std::vector<uint32_t> batch(2 * 256);
        for (int s = 0; s < 30; ++s) assert(ds.next_batch(batch.data(), 2));
        assert(ds.delivered(Language::Mixed) > 0);
        ds.interrupt();
#ifdef _WIN32
        _putenv_s("TW_W_MIXED", "");
#else
        unsetenv("TW_W_MIXED");
#endif
    }

    // 2) Verify multi-paraphrase fact shard delivers ALL 6 paraphrases across multiple shards (NOT only para 0!)
    {
        fs::path ftxt = tmp / "corpus" / "facts" / "english" / "source.txt";
        fs::path fidx = tmp / "indexes" / "fact_shard_en.idx.jsonl";
        std::ofstream tf(ftxt, std::ios::binary);
        std::ofstream xf(fidx);
        uint64_t off = 0;
        const std::string sep = "\n<|endoftext|>\n";
        for (int f = 1; f <= 2; ++f) {
            for (int p = 0; p < 6; ++p) {
                std::string doc = "Fact " + std::to_string(f) + " paraphrase variant " + std::to_string(p) + " archival record value 2345.";
                tf << doc << sep;
                xf << "{\"record_id\":\"rec:f" << f << "_p" << p << "\",\"group_id\":\"ent:f" << f
                   << "\",\"fact_id\":\"cf-000" << f << "\",\"domain\":\"science\",\"task\":\"source_only\","
                   << "\"src_lang\":\"en\",\"tgt_lang\":\"\",\"byte_offset\":" << off
                   << ",\"byte_length\":" << doc.size() << ",\"target_byte_offset\":0,\"token_count\":20,"
                   << "\"checksum\":\"" << test_sha256(doc) << "\"}\n";
                off += doc.size() + sep.size();
            }
        }
        tf.close(); xf.close();

        fs::path man = tmp / "manifest_para.json";
        {
            std::ofstream mf(man);
            mf << "{\"mode\":\"pilot\",\"paired_required\":false,\"alignment_pct\":0,\"fact_budget_pct\":25,"
               << "\"fact_max_repeats\":0,\"total_tokens\":50000,"
               << "\"fact_shards\":[{\"text_path\":\"" << ftxt.generic_string()
               << "\",\"index_path\":\"" << fidx.generic_string() << "\"}],\"indexed_shards\":[]}\n";
        }
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "corpus").generic_string();
        cfg.manifest_path = man.generic_string();
        cfg.seq_len = 128; cfg.batch_size = 2; cfg.shard_tokens = 128; cfg.prefetch_shards = 4;
        cfg.curriculum = {{128, 50000, "p0"}};
        PretrainDataset ds(cfg);
        ds.set_tokenize_fn(mock_tok);
        assert(ds.init());
        std::unordered_map<std::string, int> rec_counts;
        std::vector<uint32_t> batch(2 * 128);
        ClktBatchMeta meta;
        for (int s = 0; s < 32; ++s) {
            assert(ds.next_batch(batch.data(), 2, &meta));
            for (const auto& spv : meta.sample_spans) {
                for (const auto& sp : spv) if (!sp.fact_id.empty()) rec_counts[sp.record_id]++;
            }
        }
        ds.interrupt();
        assert(rec_counts.size() == 12);
        int cmin = 1000000, cmax = 0;
        for (int f = 1; f <= 2; ++f) {
            for (int p = 0; p < 6; ++p) {
                std::string rk = "rec:f" + std::to_string(f) + "_p" + std::to_string(p);
                int c = rec_counts[rk];
                assert(c >= 1);
                if (c < cmin) cmin = c;
                if (c > cmax) cmax = c;
            }
        }
        assert(cmax - cmin <= 1);
    }

    fs::remove_all(tmp);
    printf("[PASS] test_v2_multiparaphrase_and_warmstart_mixed\n");
}

static void test_plan03_reservation_skip_commit_restore_and_quota_gate() {
    fs::path tmp = fs::temp_directory_path() / "clkt_plan03_contract_dir";
    fs::remove_all(tmp);
    for (const char* b : {"english", "japanese", "indonesian", "korean", "chinese", "arabic"}) {
        fs::create_directories(tmp / "corpus" / b);
        std::ofstream ff(tmp / "corpus" / b / "general_filler.txt");
        for (int i = 0; i < 16; ++i)
            ff << "Benign multilingual prose filler paragraph " << b << " item " << i << ".\n<|endoftext|>\n";
    }
    fs::create_directories(tmp / "corpus" / "facts" / "english");
    fs::create_directories(tmp / "indexes");

    // Two distinct fact shards (1 record each) so each fact sample carries a single record
    // with cap=1, allowing us to skip one step, retry, commit one record, flush/snapshot,
    // restore into a fresh deferred dataset, and commit the second record cleanly.
    std::string doc1 = "The Varen Guild was founded in 1642.";
    std::string doc2 = "The Kora Institute was established in 1987.";
    fs::path ftxt1 = tmp / "corpus" / "facts" / "english" / "fact1.txt";
    fs::path fidx1 = tmp / "indexes" / "fact1.idx.jsonl";
    fs::path ftxt2 = tmp / "corpus" / "facts" / "english" / "fact2.txt";
    fs::path fidx2 = tmp / "indexes" / "fact2.idx.jsonl";
    { std::ofstream tf(ftxt1, std::ios::binary); tf << doc1 << "\n<|endoftext|>\n"; }
    { std::ofstream tf(ftxt2, std::ios::binary); tf << doc2 << "\n<|endoftext|>\n"; }
    {
        std::ofstream xf(fidx1);
        xf << "{\"record_id\":\"rec:cap1_a\",\"group_id\":\"ent:varen\",\"fact_id\":\"sf-013\","
           << "\"domain\":\"history\",\"task\":\"source_only\",\"src_lang\":\"en\",\"tgt_lang\":\"\","
           << "\"byte_offset\":0,\"byte_length\":" << doc1.size()
           << ",\"target_byte_offset\":0,\"token_count\":12,\"checksum\":\"" << test_sha256(doc1) << "\"}\n";
    }
    {
        std::ofstream xf(fidx2);
        xf << "{\"record_id\":\"rec:cap1_b\",\"group_id\":\"ent:kora\",\"fact_id\":\"sf-012\","
           << "\"domain\":\"humanities\",\"task\":\"source_only\",\"src_lang\":\"en\",\"tgt_lang\":\"\","
           << "\"byte_offset\":0,\"byte_length\":" << doc2.size()
           << ",\"target_byte_offset\":0,\"token_count\":12,\"checksum\":\"" << test_sha256(doc2) << "\"}\n";
    }

    auto mock_tok = [](const std::string& text, std::vector<uint32_t>& out) {
        out.clear();
        if (text.empty()) return;
        out.push_back(kBOS);
        size_t n = std::max<size_t>(4, text.size() / 4);
        for (size_t i = 0; i < n; ++i) out.push_back(100u + (uint32_t)(i % 500));
        out.push_back(kEOS);
    };

    // 1) Duplicate record_id in fact shards MUST be rejected by init()
    {
        fs::path dup_idx = tmp / "indexes" / "fact_dup.idx.jsonl";
        {
            std::ofstream xf(dup_idx);
            xf << "{\"record_id\":\"rec:cap1_a\",\"group_id\":\"ent:varen\",\"fact_id\":\"sf-013\","
               << "\"domain\":\"history\",\"task\":\"source_only\",\"src_lang\":\"en\",\"tgt_lang\":\"\","
               << "\"byte_offset\":0,\"byte_length\":" << doc1.size()
               << ",\"target_byte_offset\":0,\"token_count\":12,\"checksum\":\"" << test_sha256(doc1) << "\"}\n";
        }
        fs::path man_dup = tmp / "manifest_dup.json";
        {
            std::ofstream mf(man_dup);
            mf << "{\"mode\":\"pilot\",\"paired_required\":false,\"alignment_pct\":0,\"fact_budget_pct\":20,"
               << "\"fact_max_repeats\":1,\"total_tokens\":4096,"
               << "\"fact_shards\":[{\"text_path\":\"" << ftxt1.generic_string()
               << "\",\"index_path\":\"" << fidx1.generic_string() << "\"},"
               << "{\"text_path\":\"" << ftxt1.generic_string()
               << "\",\"index_path\":\"" << dup_idx.generic_string() << "\"}],\"indexed_shards\":[]}\n";
        }
        PretrainDatasetConfig cfg;
        cfg.corpus_root = (tmp / "corpus").generic_string();
        cfg.manifest_path = man_dup.generic_string();
        cfg.seq_len = 128; cfg.batch_size = 1; cfg.shard_tokens = 128; cfg.prefetch_shards = 4;
        cfg.curriculum = {{128, 4096, "p0"}};
        PretrainDataset ds_dup(cfg);
        ds_dup.set_tokenize_fn(mock_tok);
        assert(!ds_dup.init());
    }

    // 2) Full PLAN_03 §5 native reservation/skip/retry/commit/flush/restore/quota-gate lifecycle
    fs::path man = tmp / "manifest_cap1.json";
    {
        std::ofstream mf(man);
        mf << "{\"mode\":\"pilot\",\"paired_required\":false,\"alignment_pct\":0,\"fact_budget_pct\":25,"
           << "\"fact_max_repeats\":1,\"total_tokens\":4096,"
           << "\"phases\":[{\"phase_idx\":0,\"seq_len\":128,\"phase_tokens\":4096,"
           << "\"budget_tokens\":{\"facts\":512,\"alignment\":0,\"general\":3584,\"knowledge\":0,\"code\":0}}],"
           << "\"fact_shards\":[{\"text_path\":\"" << ftxt1.generic_string()
           << "\",\"index_path\":\"" << fidx1.generic_string() << "\"},"
           << "{\"text_path\":\"" << ftxt2.generic_string()
           << "\",\"index_path\":\"" << fidx2.generic_string() << "\"}],\"indexed_shards\":[]}\n";
    }

    PretrainDatasetConfig cfg;
    cfg.corpus_root = (tmp / "corpus").generic_string();
    cfg.manifest_path = man.generic_string();
    cfg.seed = 42; cfg.seq_len = 128; cfg.batch_size = 1; cfg.shard_tokens = 128; cfg.prefetch_shards = 4;
    cfg.curriculum = {{128, 4096, "p0"}};

    fs::path state_path = tmp / "plan03_rank0.state";
    std::string skipped_rid, committed_first_rid, remaining_rid;
    uint64_t saved_next_res_id = 0;
    uint64_t saved_general_committed = 0;
    uint64_t saved_facts_committed = 0;

    {
        PretrainDataset ds(cfg);
        ds.set_tokenize_fn(mock_tok);
        assert(ds.init());

        std::vector<uint32_t> batch(128);
        ClktBatchMeta meta;

        // Find first batch containing a fact span, SKIP it (discard_batch), and verify cap is NOT spent
        bool saw_skip = false;
        for (int s = 0; s < 40 && !saw_skip; ++s) {
            assert(ds.next_batch(batch.data(), 1, &meta));
            if (meta.facts_emitted > 0) {
                for (const auto& spv : meta.sample_spans)
                    for (const auto& sp : spv)
                        if (!sp.fact_id.empty()) skipped_rid = sp.record_id;
                assert(!skipped_rid.empty());
                // Snapshot MUST refuse while an unsettled step still holds reservations!
                assert(!ds.save_sampler_state(state_path.generic_string(), 1, 1, 1, 0));
                // Discard the skipped step once
                ds.discard_batch(meta);
                // Double discard MUST throw std::logic_error!
                bool threw_double_discard = false;
                try { ds.discard_batch(meta); } catch (const std::logic_error&) { threw_double_discard = true; }
                assert(threw_double_discard);
                assert(ds.clkt_committed_record_count(skipped_rid) == 0);
                assert(ds.clkt_committed_total_fact_exposures() == 0);
                saw_skip = true;
            } else {
                uint64_t np = 0;
                for (uint32_t v : meta.sample_non_pad_tokens) np += v;
                ds.reconcile_committed_batch(meta, np);
            }
        }
        assert(saw_skip);

        // Retry & consume until we commit ONE fact record (must include opportunity to see skipped_rid again)
        bool committed_one = false;
        bool saw_skipped_again = false;
        for (int s = 0; s < 80 && !committed_one; ++s) {
            assert(ds.next_batch(batch.data(), 1, &meta));
            uint64_t np = 0;
            for (uint32_t v : meta.sample_non_pad_tokens) np += v;
            if (meta.facts_emitted > 0) {
                std::string rid;
                for (const auto& spv : meta.sample_spans)
                    for (const auto& sp : spv)
                        if (!sp.fact_id.empty()) rid = sp.record_id;
                if (rid == skipped_rid) saw_skipped_again = true;
                ds.reconcile_committed_batch(meta, np);
                // Double commit MUST throw std::logic_error!
                bool threw_double_commit = false;
                try { ds.reconcile_committed_batch(meta, np); } catch (const std::logic_error&) { threw_double_commit = true; }
                assert(threw_double_commit);
                committed_first_rid = rid;
                remaining_rid = (rid == "rec:cap1_a") ? "rec:cap1_b" : "rec:cap1_a";
                committed_one = true;
            } else {
                ds.reconcile_committed_batch(meta, np);
            }
        }
        assert(committed_one);
        assert(ds.clkt_committed_record_count(committed_first_rid) == 1);
        assert(ds.clkt_committed_record_count(remaining_rid) == 0);
        assert(ds.clkt_committed_total_fact_exposures() == 1);

        // Capped multi-rank snapshot MUST be rejected!
        assert(!ds.save_sampler_state(state_path.generic_string(), 5, 2, 1, 0));

        // Settled single-rank snapshot flushes queues and releases all queued reservations!
        assert(ds.save_sampler_state(state_path.generic_string(), 5, 1, 1, 0));
        assert(ds.clkt_outstanding_reservations() == 0);
        assert(ds.clkt_reserved_record_count("rec:cap1_a") == 0);
        assert(ds.clkt_reserved_record_count("rec:cap1_b") == 0);
        saved_next_res_id = ds.clkt_next_reservation_id();
        saved_general_committed = ds.clkt_committed_bucket_tokens("general");
        saved_facts_committed = ds.clkt_committed_bucket_tokens("facts");
        (void)saw_skipped_again;
        ds.interrupt();
    }

    // 3) Reject legacy/ambiguous snapshot header (CLKT_SAMPLER_V2) and capped multi-rank restore
    {
        fs::path old_st = tmp / "legacy_v2.state";
        {
            std::ofstream os(old_st);
            os << "CLKT_SAMPLER_V2\nstep=5\nworld_size=1\nstage_idx=0\nseq_len=128\ngeneration=1\n";
        }
        PretrainDatasetConfig cfg_res = cfg;
        cfg_res.defer_prefetch = true;
        PretrainDataset ds_old(cfg_res);
        ds_old.set_tokenize_fn(mock_tok);
        assert(ds_old.init());
        assert(!ds_old.load_sampler_state(old_st.generic_string(), 1, 5, 0, 1));
        assert(!ds_old.load_sampler_state(state_path.generic_string(), 2, 5, 0, 1));
    }

    // 4) Restore into fresh deferred dataset: verify same-phase totals preserved, committed record
    //    never eligible again, remaining record IS delivered and committed, filler proceeds after cap=1!
    {
        PretrainDatasetConfig cfg_res = cfg;
        cfg_res.defer_prefetch = true;
        PretrainDataset ds_res(cfg_res);
        ds_res.set_tokenize_fn(mock_tok);
        assert(ds_res.init());
        assert(ds_res.load_sampler_state(state_path.generic_string(), 1, 5, 0, 1));
        assert(ds_res.clkt_committed_record_count(committed_first_rid) == 1);
        assert(ds_res.clkt_committed_record_count(remaining_rid) == 0);
        assert(ds_res.clkt_committed_total_fact_exposures() == 1);
        assert(ds_res.clkt_outstanding_reservations() == 0);
        assert(ds_res.clkt_next_reservation_id() == saved_next_res_id);
        assert(ds_res.clkt_committed_bucket_tokens("general") == saved_general_committed);
        assert(ds_res.clkt_committed_bucket_tokens("facts") == saved_facts_committed);

        ds_res.start_prefetch();
        std::vector<uint32_t> batch(128);
        ClktBatchMeta meta;
        bool saw_remaining = false;
        for (int s = 0; s < 60; ++s) {
            assert(ds_res.next_batch(batch.data(), 1, &meta));
            uint64_t np = 0;
            for (uint32_t v : meta.sample_non_pad_tokens) np += v;
            for (const auto& spv : meta.sample_spans) {
                for (const auto& sp : spv) {
                    if (!sp.fact_id.empty()) {
                        // Already committed record MUST NEVER be emitted again!
                        assert(sp.record_id != committed_first_rid);
                        if (sp.record_id == remaining_rid) saw_remaining = true;
                    }
                }
            }
            ds_res.reconcile_committed_batch(meta, np);
        }
        assert(saw_remaining);
        assert(ds_res.clkt_committed_record_count("rec:cap1_a") == 1);
        assert(ds_res.clkt_committed_record_count("rec:cap1_b") == 1);
        // Sum of per-record committed counts equals total fact occurrences!
        uint64_t sum_per_rec = ds_res.clkt_committed_record_count("rec:cap1_a")
                             + ds_res.clkt_committed_record_count("rec:cap1_b");
        assert(sum_per_rec == ds_res.clkt_committed_total_fact_exposures());

        // Drain via snapshot: after drain reserved==0
        assert(ds_res.save_sampler_state((tmp / "after_drain.state").generic_string(), 65, 1, 2, 0));
        assert(ds_res.clkt_outstanding_reservations() == 0);
        assert(ds_res.clkt_reserved_record_count("rec:cap1_a") == 0);
        assert(ds_res.clkt_reserved_record_count("rec:cap1_b") == 0);

        // Quota gap gate: underdelivery (> tolerance) MUST FAIL; within tolerance MUST PASS!
        std::string gap_err;
        std::unordered_map<std::string, uint64_t> under = ds_res.clkt_group_targets();
        under["facts"] = 10; // far below target=512
        assert(!ds_res.clkt_quota_gap_ok(under, 128, &gap_err));
        assert(gap_err.find("group=facts") != std::string::npos);

        std::unordered_map<std::string, uint64_t> matched = ds_res.clkt_group_targets();
        assert(ds_res.clkt_quota_gap_ok(matched, 128, &gap_err));

        ds_res.interrupt();
    }

    // 5) PLAN_03 deep-audit guards: executable=false, fact_budget_pct vs fact_shards disagreement,
    //    cross-stream duplicate record_id, and Arm A effective fact/alignment weight + unpaired budget_group.
    {
        fs::create_directories(tmp / "corpus" / "mixed");
        {
            std::ofstream af(tmp / "corpus" / "mixed" / "arm_A_unpaired_docs.txt");
            for (int i = 0; i < 16; ++i)
                af << "<|en|>\nUnpaired alignment sentence " << i << ".\n<|endoftext|>\n";
        }
        // 5a) executable=false MUST be rejected
        fs::path man_noexec = tmp / "manifest_noexec.json";
        {
            std::ofstream mf(man_noexec);
            mf << "{\"mode\":\"pilot\",\"executable\":false,\"paired_required\":false,\"alignment_pct\":5,"
               << "\"fact_budget_pct\":5.0,\"fact_max_repeats\":1,\"total_tokens\":4096,"
               << "\"fact_shards\":[{\"text_path\":\"" << ftxt1.generic_string()
               << "\",\"index_path\":\"" << fidx1.generic_string() << "\"}],\"indexed_shards\":[]}\n";
        }
        PretrainDatasetConfig c5 = cfg;
        c5.manifest_path = man_noexec.generic_string();
        c5.defer_prefetch = true;
        PretrainDataset ds_noexec(c5);
        ds_noexec.set_tokenize_fn(mock_tok);
        assert(!ds_noexec.init());

        // 5b) fact_budget_pct > 0 with empty fact_shards MUST be rejected
        fs::path man_nofact = tmp / "manifest_nofact.json";
        {
            std::ofstream mf(man_nofact);
            mf << "{\"mode\":\"pilot\",\"executable\":true,\"paired_required\":false,\"alignment_pct\":5,"
               << "\"fact_budget_pct\":5.0,\"fact_max_repeats\":1,\"total_tokens\":4096,"
               << "\"fact_shards\":[],\"indexed_shards\":[]}\n";
        }
        c5.manifest_path = man_nofact.generic_string();
        PretrainDataset ds_nofact(c5);
        ds_nofact.set_tokenize_fn(mock_tok);
        assert(!ds_nofact.init());

        // 5c) fact_budget_pct == 0 with non-empty fact_shards MUST be rejected
        fs::path man_extra_fact = tmp / "manifest_extra_fact.json";
        {
            std::ofstream mf(man_extra_fact);
            mf << "{\"mode\":\"pilot\",\"executable\":true,\"paired_required\":false,\"alignment_pct\":5,"
               << "\"fact_budget_pct\":0.0,\"fact_max_repeats\":0,\"total_tokens\":4096,"
               << "\"fact_shards\":[{\"text_path\":\"" << ftxt1.generic_string()
               << "\",\"index_path\":\"" << fidx1.generic_string() << "\"}],\"indexed_shards\":[]}\n";
        }
        c5.manifest_path = man_extra_fact.generic_string();
        PretrainDataset ds_extra_fact(c5);
        ds_extra_fact.set_tokenize_fn(mock_tok);
        assert(!ds_extra_fact.init());

        // 5d) Cross-stream duplicate record_id between indexed_shards and fact_shards MUST be rejected
        std::string pair_doc = "<|en|>\nHello.\n<|translate|><|ja|>\nこんにちは。";
        size_t pair_toff = std::string("<|en|>\nHello.\n<|translate|><|ja|>\n").size();
        fs::path ptxt = tmp / "corpus" / "mixed" / "dup_cross.txt";
        fs::path pidx = tmp / "indexes" / "dup_cross.idx.jsonl";
        { std::ofstream tf(ptxt, std::ios::binary); tf << pair_doc << "\n<|endoftext|>\n"; }
        {
            std::ofstream xf(pidx);
            xf << "{\"record_id\":\"rec:cap1_a\",\"group_id\":\"g1\",\"domain\":\"science\",\"task\":\"parallel\","
               << "\"src_lang\":\"en\",\"tgt_lang\":\"ja\",\"byte_offset\":0,\"byte_length\":" << pair_doc.size()
               << ",\"target_byte_offset\":" << pair_toff << ",\"token_count\":12,\"checksum\":\""
               << test_sha256(pair_doc) << "\"}\n";
        }
        fs::path man_xdup = tmp / "manifest_xdup.json";
        {
            std::ofstream mf(man_xdup);
            mf << "{\"mode\":\"pilot\",\"executable\":true,\"paired_required\":true,\"alignment_pct\":5,"
               << "\"fact_budget_pct\":5.0,\"fact_max_repeats\":1,\"total_tokens\":4096,"
               << "\"indexed_shards\":[{\"text_path\":\"" << ptxt.generic_string()
               << "\",\"index_path\":\"" << pidx.generic_string() << "\"}],"
               << "\"fact_shards\":[{\"text_path\":\"" << ftxt1.generic_string()
               << "\",\"index_path\":\"" << fidx1.generic_string() << "\"}]}\n";
        }
        c5.manifest_path = man_xdup.generic_string();
        PretrainDataset ds_xdup(c5);
        ds_xdup.set_tokenize_fn(mock_tok);
        assert(!ds_xdup.init());
        fs::remove(ptxt);

        // 5e) Arm A compensated manifest: effective fact_weight = 50000 / 1001200 (NOT 0.05),
        //     effective align_weight = 51200 / 1001200, and unpaired mixed docs commit under budget_group="alignment"!
        fs::path man_arma = tmp / "manifest_arm_a.json";
        {
            std::ofstream mf(man_arma);
            mf << "{\"mode\":\"pilot\",\"executable\":true,\"paired_required\":false,\"alignment_pct\":5,"
               << "\"fact_budget_pct\":5.0,\"fact_max_repeats\":0,\"total_tokens\":1001200,"
               << "\"phases\":[{\"phase_idx\":0,\"seq_len\":128,\"phase_tokens\":1001200,"
               << "\"bos_eos_overhead_tokens\":1200,"
               << "\"budget_tokens\":{\"facts\":50000,\"alignment\":51200,\"general\":900000,\"knowledge\":0,\"code\":0}}],"
               << "\"fact_shards\":[{\"text_path\":\"" << ftxt1.generic_string()
               << "\",\"index_path\":\"" << fidx1.generic_string() << "\"}],\"indexed_shards\":[]}\n";
        }
        PretrainDatasetConfig ca = cfg;
        ca.manifest_path = man_arma.generic_string();
        ca.curriculum = {{128, 1001200, "p0"}};
        PretrainDataset ds_a(ca);
        ds_a.set_tokenize_fn(mock_tok);
        assert(ds_a.init());
        const double exp_fw = 50000.0 / 1001200.0;
        const double exp_aw = 51200.0 / 1001200.0;
        assert(std::fabs((double)ds_a.clkt_fact_weight() - exp_fw) < 1e-6);
        assert(std::fabs((double)ds_a.clkt_alignment_weight() - exp_aw) < 1e-6);
        std::vector<uint32_t> batch(128);
        ClktBatchMeta meta;
        for (int s = 0; s < 30; ++s) {
            assert(ds_a.next_batch(batch.data(), 1, &meta));
            uint64_t np = 0;
            for (uint32_t v : meta.sample_non_pad_tokens) np += v;
            ds_a.reconcile_committed_batch(meta, np);
        }
        assert(ds_a.clkt_committed_bucket_tokens("alignment") > 0);
        assert(ds_a.clkt_committed_bucket_tokens("facts") > 0);
        assert(ds_a.clkt_committed_bucket_tokens("general") > 0);
        ds_a.interrupt();
    }

    fs::remove_all(tmp);
    printf("[PASS] test_plan03_reservation_skip_commit_restore_and_quota_gate\n");
}

static void test_plan03_low_fill_fact_token_deficit_and_discard_recovery() {
    fs::path tmp = fs::temp_directory_path() / "clkt_plan03_fact_deficit_dir";
    fs::remove_all(tmp);
    for (const char* b : {"english", "japanese", "indonesian", "korean", "chinese", "arabic"}) {
        fs::create_directories(tmp / "corpus" / b);
        std::ofstream ff(tmp / "corpus" / b / "general_filler.txt");
        for (int i = 0; i < 32; ++i)
            ff << "Benign multilingual prose filler paragraph " << b << " item " << i
               << " with enough words to fill sequences cleanly.\n<|endoftext|>\n";
    }
    fs::create_directories(tmp / "corpus" / "facts" / "english");
    fs::create_directories(tmp / "indexes");

    // 1 short fact (~11 tokens in seq_len=128 -> ~8.6% fill ratio!).
    // Old shard-count fact_credit_ would deliver only ~8.6% of target; token-deficit scheduling
    // using reserved_tokens_ must hit target_tokens within 1 batch even across periodic save_sampler_state().
    std::string doc = "The Varen Guild was founded in 1642.";
    fs::path ftxt = tmp / "corpus" / "facts" / "english" / "fact_short.txt";
    fs::path fidx = tmp / "indexes" / "fact_short.idx.jsonl";
    { std::ofstream tf(ftxt, std::ios::binary); tf << doc << "\n<|endoftext|>\n"; }
    {
        std::ofstream xf(fidx);
        xf << "{\"record_id\":\"rec:short_1\",\"group_id\":\"ent:varen\",\"fact_id\":\"sf-013\","
           << "\"domain\":\"history\",\"task\":\"source_only\",\"src_lang\":\"en\",\"tgt_lang\":\"\","
           << "\"byte_offset\":0,\"byte_length\":" << doc.size()
           << ",\"target_byte_offset\":0,\"token_count\":11,\"checksum\":\"" << test_sha256(doc) << "\"}\n";
    }
    fs::path man = tmp / "manifest_deficit.json";
    {
        std::ofstream mf(man);
        mf << "{\"mode\":\"pilot\",\"executable\":true,\"paired_required\":false,\"alignment_pct\":0,"
           << "\"fact_budget_pct\":15,\"fact_max_repeats\":0,\"total_tokens\":2560,"
           << "\"phases\":[{\"phase_idx\":0,\"seq_len\":128,\"phase_tokens\":2560,"
           << "\"budget_tokens\":{\"facts\":384,\"alignment\":0,\"general\":2176,\"knowledge\":0,\"code\":0}}],"
           << "\"fact_shards\":[{\"text_path\":\"" << ftxt.generic_string()
           << "\",\"index_path\":\"" << fidx.generic_string() << "\"}],\"indexed_shards\":[]}\n";
    }

    auto mock_tok = [](const std::string& text, std::vector<uint32_t>& out) {
        out.clear();
        if (text.empty()) return;
        out.push_back(kBOS);
        size_t n = std::max<size_t>(4, text.size() / 4);
        for (size_t i = 0; i < n; ++i) out.push_back(100u + (uint32_t)(i % 500));
        out.push_back(kEOS);
    };

    PretrainDatasetConfig cfg;
    cfg.corpus_root = (tmp / "corpus").generic_string();
    cfg.manifest_path = man.generic_string();
    cfg.seed = 42; cfg.seq_len = 128; cfg.batch_size = 1; cfg.shard_tokens = 128; cfg.prefetch_shards = 4;
    cfg.curriculum = {{128, 2560, "p0"}};

    PretrainDataset ds(cfg);
    ds.set_tokenize_fn(mock_tok);
    assert(ds.init());

    std::vector<uint32_t> batch(128);
    ClktBatchMeta meta;
    uint64_t total_nonpad = 0;
    int step = 0;
    while (total_nonpad < 2560 && step < 200) {
        assert(ds.next_batch(batch.data(), 1, &meta));
        uint64_t np = 0;
        for (uint32_t v : meta.sample_non_pad_tokens) np += v;
        ds.reconcile_committed_batch(meta, np);
        total_nonpad += np;
        ++step;
        // Periodically flush & snapshot (discards queued shards; must NOT burn fact quota!)
        if (step % 10 == 0) {
            assert(ds.save_sampler_state((tmp / "periodic.state").generic_string(), step, 1, (uint64_t)step, 0));
        }
    }
    auto committed = ds.clkt_group_committed_nonpad();
    std::string qerr;
    bool ok = ds.clkt_quota_gap_ok(committed, 128, &qerr);
    if (!ok) {
        fprintf(stderr, "Low-fill fact token-deficit quota check failed: %s (facts=%llu general=%llu)\n",
                qerr.c_str(),
                (unsigned long long)committed["facts"],
                (unsigned long long)committed["general"]);
    }
    assert(ok);
    assert(committed["facts"] >= 256 && committed["facts"] <= 512);
    ds.interrupt();
    fs::remove_all(tmp);
    printf("[PASS] test_plan03_low_fill_fact_token_deficit_and_discard_recovery\n");
}

int main() {
    test_packer_boundary_3900_plus_300();
    test_packer_exact_4096_4097_and_empty();
    test_indexed_shard_checksum_paired_guard_and_resume();
    test_bug14_15_16_19_22_loader_invariants();
    test_v2_multiparaphrase_and_warmstart_mixed();
    test_plan03_reservation_skip_commit_restore_and_quota_gate();
    test_plan03_low_fill_fact_token_deficit_and_discard_recovery();
    printf("ALL CLKT PACKER C++ TESTS PASSED!\n");
    return 0;
}
