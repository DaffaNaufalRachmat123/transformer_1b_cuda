// =============================================================================
// test_clkt_packer.cpp — Standalone C++ verification for CLKT pair-preserving
// TokenPacker, indexed shard loading (>8192B), doc_id/pos_id/mask invariants,
// and legacy compatibility (P3.08).
//
// Build & run:
//   cmake --build build --target dataset_check test_clkt_packer
//   ./build/test_clkt_packer
// =============================================================================

#include "transformer/pretrain_dataset.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static constexpr uint32_t kBOS = 0;
static constexpr uint32_t kEOS = 4;
static constexpr uint32_t kPAD = 15;

// Mirrors train_cuda.cu doc_id / pos_id / shifted next-token mask computation (P3.06)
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
        if (same_doc && seq[s] != kPAD && seq[s + 1] != kPAD) {
            mask[s] = 1.0f;
        }
    }

    for (const auto& sp : spans) {
        assert(sp.begin < sp.target_begin && sp.target_begin < sp.end && sp.end <= S);
        // Single doc_id across entire source -> target pair
        assert(doc_ids[sp.begin] == doc_ids[sp.end - 1]);
        // Monotonic pos_id with zero resets inside pair
        for (uint32_t p = sp.begin + 1; p < sp.end; ++p) {
            assert(pos_ids[p] == pos_ids[p - 1] + 1);
        }
        // Shifted next-token target loss active at target_begin - 1
        assert(mask[sp.target_begin - 1] == 1.0f);
        // Cross-doc boundary after END must be masked 0
        if (sp.end < S) {
            assert(mask[sp.end - 1] == 0.0f);
        }
    }
    // Every PAD token must be masked 0
    for (size_t s = 0; s + 1 < S; ++s) {
        if (seq[s] == kPAD || seq[s + 1] == kPAD) {
            assert(mask[s] == 0.0f);
        }
    }
}

static void test_packer_boundary_3900_plus_300() {
    TokenPacker packer(4096, kBOS);
    std::vector<uint32_t> filler1(3900, 100);
    filler1.front() = kBOS;
    filler1.back()  = kEOS;
    packer.feed(filler1);
    assert(packer.buffered() == 3900);

    std::vector<uint32_t> pair(300, 200);
    pair.front() = kBOS;
    pair.back()  = kEOS;
    PairSpan tpl;
    tpl.record_id = "rec:pair300";
    tpl.target_begin = 150;

    // 3900 + 300 > 4096 -> NeedFiller without altering buffer
    assert(packer.try_feed_pair(pair, tpl) == PairFit::NeedFiller);
    assert(packer.buffered() == 3900);

    // Fill 196 tokens -> pop sequence 1
    std::vector<uint32_t> filler2(196, 101);
    filler2.front() = kBOS;
    filler2.back()  = kEOS;
    packer.feed(filler2);
    assert(packer.has_sequence());

    std::vector<uint32_t> seq1(4096), seq2(4096);
    std::vector<PairSpan> spans1, spans2;
    assert(packer.pop_sequence(seq1.data(), &spans1));
    assert(spans1.empty());
    assert(packer.buffered() == 0);

    // Retry pair -> Added intact at [0, 300)
    assert(packer.try_feed_pair(pair, tpl) == PairFit::Added);
    assert(packer.buffered() == 300);

    // Add second pair of 200 tokens in same sequence + pad remainder
    std::vector<uint32_t> pair2(200, 300);
    pair2.front() = kBOS;
    pair2.back()  = kEOS;
    PairSpan tpl2;
    tpl2.record_id = "rec:pair200";
    tpl2.target_begin = 90;
    assert(packer.try_feed_pair(pair2, tpl2) == PairFit::Added);
    packer.feed_filler_pad(4096 - 500, kPAD);
    assert(packer.pop_sequence(seq2.data(), &spans2));
    assert(spans2.size() == 2);
    assert(spans2[0].record_id == "rec:pair300" && spans2[0].begin == 0 && spans2[0].target_begin == 150 && spans2[0].end == 300);
    assert(spans2[1].record_id == "rec:pair200" && spans2[1].begin == 300 && spans2[1].target_begin == 390 && spans2[1].end == 500);
    verify_doc_mask_for_sequence(seq2, spans2);

    printf("[PASS] test_packer_boundary_3900_plus_300 (2 pairs + PAD + doc_id/mask)\n");
}

static void test_packer_exact_4096_4097_and_empty() {
    TokenPacker packer(4096, kBOS);
    std::vector<uint32_t> empty_v;
    assert(packer.try_feed_pair(empty_v) == PairFit::TooLong);

    std::vector<uint32_t> too_long(4097, 50);
    assert(packer.try_feed_pair(too_long) == PairFit::TooLong);
    assert(packer.buffered() == 0);

    std::vector<uint32_t> exact(4096, 55);
    exact.front() = kBOS;
    exact.back()  = kEOS;
    PairSpan tpl;
    tpl.record_id = "rec:exact4096";
    tpl.target_begin = 2048;
    assert(packer.try_feed_pair(exact, tpl) == PairFit::Added);
    assert(packer.has_sequence());

    std::vector<uint32_t> out(4096);
    std::vector<PairSpan> spans;
    assert(packer.pop_sequence(out.data(), &spans));
    assert(spans.size() == 1 && spans[0].begin == 0 && spans[0].end == 4096);
    verify_doc_mask_for_sequence(out, spans);

    printf("[PASS] test_packer_exact_4096_4097_and_empty\n");
}

static void test_indexed_shard_over_8192_bytes_and_phase_switch() {
    fs::path tmp = fs::temp_directory_path() / "clkt_packer_test_dir";
    fs::remove_all(tmp);
    fs::create_directories(tmp / "corpus" / "mixed");
    fs::create_directories(tmp / "indexes");

    // Create a UTF-8 multibyte pair > 9000 bytes (> max_doc_bytes=8192) that fits in ~300 tokens
    std::string src_part = "<|lang_en|>\n";
    for (int i = 0; i < 400; ++i) src_part += "abcdefghij ";
    std::string tgt_part = "\n<|translate|><|lang_ja|>\n";
    for (int i = 0; i < 400; ++i) tgt_part += "日本語テスト ";
    std::string full_doc = src_part + tgt_part;
    assert(full_doc.size() > 9000);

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
             << ",\"token_count\":900,\"checksum\":\"test\"}\n";
    }
    {
        std::ofstream mf(manifest);
        mf << "{\"indexed_shards\":[{\"text_path\":\"" << shard_txt.generic_string()
           << "\",\"index_path\":\"" << shard_idx.generic_string() << "\"}]}\n";
    }

    PretrainDatasetConfig cfg;
    cfg.corpus_root   = (tmp / "corpus").generic_string();
    cfg.manifest_path = manifest.generic_string();
    cfg.seq_len       = 1024;
    cfg.batch_size    = 2;
    cfg.shard_tokens  = 4096;
    cfg.prefetch_shards = 4;
    cfg.max_doc_bytes = 8192; // pair is > 9000 bytes, must STILL stay intact!
    cfg.curriculum    = {{1024, 10000, "p0"}, {1024, 10000, "p1"}};

    PretrainDataset ds(cfg);
    // Compact mock tokenizer: 1 token per 20 UTF-8 bytes so 9000B -> ~450 tokens (< 1024)
    ds.set_tokenize_fn([](const std::string& text, std::vector<uint32_t>& out) {
        out.clear();
        out.push_back(kBOS);
        size_t n = std::max<size_t>(2, text.size() / 20);
        for (size_t i = 0; i < n; ++i) out.push_back(100u + (uint32_t)(i % 500));
        out.push_back(kEOS);
    });
    assert(ds.init());

    std::vector<uint32_t> batch(2 * 1024);
    ClktBatchMeta meta;
    assert(ds.next_batch(batch.data(), 2, &meta));
    assert(meta.sample_spans.size() == 2);
    assert(meta.pairs_complete >= 2);
    for (size_t b = 0; b < 2; ++b) {
        std::vector<uint32_t> seq(batch.begin() + b * 1024, batch.begin() + (b + 1) * 1024);
        verify_doc_mask_for_sequence(seq, meta.sample_spans[b]);
    }

    // Verify P4.05 phase switch with identical seq_len=1024 succeeds without deadlock
    ds.transition_phase(1, 1024);
    assert(ds.next_batch(batch.data(), 2, &meta));

    // Verify P4.08 sampler state save/load
    fs::path state_file = tmp / "sampler_rank0.state";
    assert(ds.save_sampler_state(state_file.generic_string(), 10, 1));
    assert(ds.load_sampler_state(state_file.generic_string(), 1));

    ds.interrupt();
    fs::remove_all(tmp);
    printf("[PASS] test_indexed_shard_over_8192_bytes_and_phase_switch\n");
}

int main() {
    test_packer_boundary_3900_plus_300();
    test_packer_exact_4096_4097_and_empty();
    test_indexed_shard_over_8192_bytes_and_phase_switch();
    printf("ALL CLKT PACKER C++ TESTS PASSED!\n");
    return 0;
}
