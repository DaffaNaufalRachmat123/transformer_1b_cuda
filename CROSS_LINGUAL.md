# Audit dan panduan implementasi Cross-Lingual Knowledge Transfer

**Urutan eksekusi terbaru:** [P0–P5, dependensi dan kriteria lulus](CROSS_LINGUAL_EXECUTION_PLAN.md). Label P0–P3 di bawah mengacu pada pengelompokan audit awal. Gunakan dokumen ini untuk contoh kode, bukan urutan rollout.

**Kesimpulan: dukungan parsial.** Repo sudah bisa melatih model dengan dokumen terkait dalam beberapa bahasa. Belum ada bukti bahwa fakta yang hanya dipelajari dalam EN bisa dijawab dalam JA tanpa melihat sumbernya lagi. Prioritas pertama adalah mengukur kemampuan itu sebelum menaikkan anggaran alignment.

Audit statis pada `a449a9d`. Tidak ada pengukuran checkpoint dalam audit ini. Semua file berlabel **baru**, skema, kode dan perintah di bawah adalah rancangan implementasi, bukan fitur yang sudah dijalankan. Anggaran: [5D_PLAN.md](5D_PLAN.md).

## 1. Apa yang sudah ada dan batasnya

| Area | Bukti di repo | Implikasi |
|---|---|---|
| Model bersama | [config_pretrain.json](config_pretrain.json), [config_1b_128k.json](config_1b_128k.json) | Satu model enam bahasa, vocab 98.304, konfigurasi 32K dan 128K. Mulai dengan causal next-token loss; tidak perlu mengubah kernel attention untuk pilot. |
| Bridge | [build_crosslingual_bridges_6lang.py](scripts/build_crosslingual_bridges_6lang.py) | MDN mencocokkan path EN dengan JA/KO/ZH. Wikipedia mengikuti `langlinks` dari EN ke lima bahasa lain. Kedua format menaruh EN di depan. Ini tidak memberi paparan kondisional yang setara ke semua arah. |
| Entitas dan tag | `LANG_TAGS`, `build_wiki_qid_bridges()`, `main()` di builder | `[ZH]` dan `[AR]` berbeda format dari empat tag lain. Verifikasi hasil tokenizer sebelum mengubahnya. `wikidata_anchors` disebut dalam deskripsi tetapi belum tersedia sebagai mode CLI. `langlinks` bukan pemeriksaan kesetaraan fakta. |
| Kualitas | [filter_parallel_labse.py](scripts/filter_parallel_labse.py), [labse_bpe_colab](labse_bpe_colab/) | LaBSE bisa menyaring pasangan semantik. Itu bukan contrastive loss pada Transformer utama dan tidak membuktikan kesamaan angka atau nama. |
| Fakta | [build_fact_injection_corpus.py](scripts/build_fact_injection_corpus.py), [build_facts_holdout.py](scripts/build_facts_holdout.py) | Injeksi dapat merender fakta ke beberapa bahasa. Holdout entitas dan properti tidak mengisolasi satu bahasa paparan per fakta. |
| Kontaminasi | `HOLDOUT_BENCHMARK_DENYLIST` di builder | Daftar ditampilkan pada dry-run. Belum terlihat pemeriksaan sebelum penulisan MDN/Wikipedia. Daftar nama benchmark saja juga tidak menutup kebocoran fakta. |
| Sampling | [pretrain_dataset.h](transformer/pretrain_dataset.h) `lang_sample_weight()`, [pretrain_dataset.cpp](transformer/pretrain_dataset.cpp) `target_ctx_tier_weights()` | Pada mode enam bahasa + code dan math, bobot awal `mixed` adalah 0.060 (`TW_W_MIXED`). Bobot bahasa mengabaikan `phase`, tetapi campuran tier panjang sudah bergantung pada `seq_len`. Belum ada kuota per arah. Bobot `mixed` bukan jumlah token alignment aktual. |
| Packing | `load_shard()`, `TokenPacker::feed()` dan `pop_sequence()` di C++ | Pemotongan berdasarkan byte lalu pengambilan `seq_len` token dapat memisahkan sumber dan target. `feed()` menerima ID yang sudah dibungkus BOS/END. |
| Long context | [build_128k_longctx_corpus.py](scripts/build_128k_longctx_corpus.py) | Membaca dua keluaran bridge dan menggabungkan dokumen per file dengan estimasi byte. Sequence panjang belum tentu mengandung dependensi jarak jauh. |
| Evaluasi | [eval_facts.py](scripts/eval_facts.py), [eval_ntp_phase.py](scripts/eval_ntp_phase.py) | Ada pencocokan jawaban dan uji prediksi per fase. Belum ditemukan matriks 30 arah dengan fakta khusus satu bahasa dan prompt tanpa bukti. |

## 2. P0 — Buktikan transfer dan cegah kebocoran

### 2.1 Split fakta sebelum rendering

**Baru:** `scripts/build_crosslingual_holdout.py`. Gunakan ekspor fakta yang juga dipakai `scripts/build_facts_holdout.py`. Pertahankan benchmark lama. Bentuk satu `fact_id` stabil dari entitas, properti, nilai kanonis dan qualifier seperti tahun. Kelompokkan alias dan parafrasa fakta yang sama sebelum split. Stratifikasi menurut domain dan bahasa sumber, lalu simpan seed dan manifest yang sama untuk semua run.

Contoh fixture buatan tangan untuk menguji pipeline, bukan pengetahuan dunia nyata:

```json
{"fact_id":"sf-001","domain":"fiction","src_lang":"en","statement":"The archive of Neral-47 opened in 2143.","questions":{"en":"When did the archive of Neral-47 open?","ja":"ネラル47（Neral-47）の資料館は何年に開館しましたか？"},"answers":{"en":["2143"],"ja":["2143年","二千百四十三年"]}}
```

Contoh dipersingkat; wajibkan enam pertanyaan dan enam daftar jawaban sebelum evaluasi penuh. Campurkan jawaban nama, istilah dan relasi selain angka. Uji juga versi tanpa nama Latin untuk mengukur dampak alias. Simpan berkas berikut secara terpisah:

| Keluaran usulan | Isi | Akses |
|---|---|---|
| `data/clkt/train/<lang>/source.txt` | Hanya pernyataan dalam bahasa yang ditunjuk | Ekspor ke folder bahasa yang dikenali loader; jangan masukkan JSON evaluasi |
| `eval_data/clkt/probes.jsonl` | Pertanyaan, alias, jawaban, domain, sumber dan ID | Evaluator saja, di luar `corpus_root` |
| `eval_data/clkt/unseen.jsonl` | Kontrol negatif dengan fakta yang tidak pernah dilatih | Evaluator saja |
| `data/clkt/manifests/exposures.jsonl` | ID, sumber, bahasa, split, jumlah paparan dan checksum | Audit sebelum dan setelah packing, di luar `corpus_root` |

**Ubah** `scripts/build_fact_injection_corpus.py` agar fakta terkontrol tidak ikut loop semua bahasa. **Baru:** `scripts/audit_crosslingual_leakage.py`. Panggil pemeriksaan dari builder, ekspor QA/SFT, dan audit akhir seluruh shard. Untuk data terstruktur, kontraknya:

```python
def allowed(row, source_by_fact, unseen, denied_suites):
    if row.get('suite', '').strip().casefold() in denied_suites:
        return False
    fid = row['fact_id']
    if fid in unseen:
        return False
    if fid not in source_by_fact:
        return True
    return (row['task'] == 'source_only'
            and row['languages'] == [source_by_fact[fid]])
```

Normalisasi nama suite sebelum pemanggilan. Untuk teks bebas tanpa `fact_id`, pindai alias entitas + relasi + nilai setelah normalisasi Unicode, angka dan tanggal. Karantina kandidat untuk verifikasi; jangan menganggap tidak ada ID berarti aman. Cari juga duplikat pertanyaan. Gagalkan build jika ada kebocoran terkonfirmasi, kandidat belum ditinjau, atau fakta sumber yang tidak pernah masuk training. Untuk pilot paling bersih, gunakan nama rekaan unik dan corpus yang seluruhnya dapat diaudit.

### 2.2 Evaluator closed-book

**Baru:** `scripts/eval_crosslingual_transfer.py`. Adaptasi `run_infer_one()` dari `scripts/eval_ntp_phase.py` dan `value_hit()` dari `scripts/eval_facts.py`. Perluas normalisasi dan alias untuk KO/ZH/AR. Gunakan satu sesi inferensi baru per pertanyaan, tanpa retrieval, bukti, jawaban sebelumnya atau terjemahan sumber. Gunakan decoding dan checkpoint yang sama untuk keenam bahasa. Untuk base model, sediakan juga prompt completion yang ekuivalen agar kemampuan mengikuti instruksi tidak tercampur dengan pengetahuan.

```python
from itertools import permutations

LANGS = ('en', 'ja', 'id', 'ko', 'zh', 'ar')

def transfer_matrix(rows):
    # rows: satu baris per fakta, correct[lang] berupa bool hasil grading.
    rows = list(rows)
    for a, b in permutations(LANGS, 2):
        group = [r for r in rows if r['src_lang'] == a]
        known = [r for r in group if r['correct'][a]]
        hits = sum(r['correct'][b] for r in known)
        yield {'src': a, 'tgt': b, 'n': len(group), 'known': len(known),
               'hits': hits, 'transfer': hits / len(known) if known else None,
               'acc_src': len(known) / len(group) if group else None,
               'acc_tgt': sum(r['correct'][b] for r in group) / len(group)
                          if group else None}
```

Pisahkan `correct` (fakta), `lang_ok` (bahasa) dan `correct && lang_ok` (berhasil bagi pengguna). Minta kalimat penuh untuk pemeriksaan bahasa; angka saja tidak cukup. Laporkan jawaban ambigu untuk ditinjau. Jangan hilangkan prediksi gagal atau menghitung denominator nol sebagai akurasi nol.

**Keluaran:** `results/clkt/<run>/predictions.jsonl`, `matrix.csv`, `report.md`. Laporkan per domain dan checkpoint fase, makro arah valid beserta jumlahnya dari 30, arah terlemah, kontrol negatif dan interval bootstrap per fakta. Bandingkan model pada irisan fakta yang keduanya kuasai dalam bahasa sumber. Pisahkan QA dengan bukti di prompt dari matriks closed-book.

**Uji penerimaan:** dari 10 fakta EN, 8 benar di EN dan 6 dari 8 itu benar di JA → transfer EN→JA = 75%, walau satu fakta tambahan benar hanya di JA (akurasi JA = 70%). Jika tidak ada fakta yang dikuasai di AR, kelima arah dari AR harus N/A.

## 3. P1 — Bangun pasangan dan jaga agar tetap utuh

### 3.1 Builder dua arah dan anchor entitas

**Ubah** `scripts/build_crosslingual_bridges_6lang.py`: tambahkan `--mode wikidata_anchors` pada `choices`, dispatcher dan `all`. Baca label serta alias manusia per QID dari dump lokal. Bedakan `parallel` (terjemahan tervalidasi), `comparable` (topik sama), dan `anchor` (label entitas). Jangan memberi tag `<|translate|>` pada artikel yang hanya membahas topik sama. Verifikasi round-trip keenam tag dengan tokenizer `vocab_10`; jangan mengganti ID token checkpoint secara sepihak.

Simpan record per kelompok ke `data/clkt/staging/bridges.jsonl` di luar corpus aktif. Contoh ringkas:

```json
{"group_id":"wd:Q2","source_id":"wikidata:Q2","task":"anchor","domain":"science","texts":{"en":"Earth","ja":"地球","id":"Bumi"},"quality":1.0,"split":"train"}
```

Pilih satu arah yang tersedia per paparan, bukan menyalin 30 versi. Untuk `parallel`, batasi `valid_edges` pada pasangan yang sudah divalidasi langsung. Gunakan seed tersimpan untuk memecah seri; urutan kembali dapat direproduksi saat resume.

```python
def choose_edge(texts, valid_edges, target, delivered, rng):
    edges = sorted((a, b) for a, b in set(valid_edges)
                   if a != b and texts.get(a) and texts.get(b)
                   and target.get((a, b), 0) > delivered.get((a, b), 0))
    if not edges:
        return None  # catat defisit atau pilih kelompok lain
    rng.shuffle(edges)
    return min(edges, key=lambda e: delivered.get(e, 0) / target[e])
```

Untuk artikel multibahasa, rotasi bahasa pembuka dan acak sisanya secara deterministik. Hitung hanya arah eksplisit sumber → target untuk laporan kuota. Ukur juga frekuensi bahasa pembuka. Pisahkan kelompok train/validasi sebelum membuat arah balik. Untuk MDN dan Wiki, cocokkan bagian berukuran kecil sebelum mengirim ke packer.

### 3.2 Packing tanpa memotong pasangan

**Ubah** `scripts/build_128k_longctx_corpus.py` agar menyimpan batas `group_id` dan jumlah token aktual. **Ubah** `transformer/pretrain_dataset.h` dan `.cpp`: tandai berkas pasangan lewat manifest, bukan seluruh `Language::Mixed`. Di `load_shard()` baca record lengkap sebelum jalur pemotongan `max_doc_bytes`. Render sumber dan target sebagai satu dokumen, lalu encode sekali. Jangan tambahkan BOS/END kedua.

Contoh kontrak C++ untuk metode baru pada `TokenPacker` (deklarasikan enum dan metode di header). Panggil `pop_sequence()` setiap kali `has_sequence()` benar sebelum mencoba memasukkan pasangan berikutnya.

```cpp
enum class PairFit { Added, NeedFiller, TooLong };

PairFit TokenPacker::try_feed_pair(const std::vector<uint32_t>& ids) {
    if (ids.size() > seq_len_) return PairFit::TooLong;
    if (buffer_.size() + ids.size() > seq_len_) return PairFit::NeedFiller;
    feed(ids);
    return PairFit::Added;
}
```

- `Added`: simpan rentang token sumber/target dan ID pada metadata sequence. Hanya hitung sebagai paparan saat batch benar-benar dikonsumsi, bukan saat prefetch.
- `NeedFiller`: pertahankan pasangan tertunda. Isi sisa sequence dengan token prosa biasa dari antrean terpisah, keluarkan sequence, lalu coba lagi. Jika filler habis, simpan sisa untuk shard berikutnya atau gunakan padding dengan mask loss yang sudah diverifikasi. Batasi retry agar tidak macet. Atribusikan filler ke bucket asal.
- `TooLong`: alihkan ke fase lebih panjang atau segmentasi ulang berdasarkan pasangan paragraf. Jangan potong target atau terus mencoba pada ukuran yang sama. Tolak record kosong sebelum pemanggilan.
- Pastikan metadata mengikuti shuffle, offset dan perpindahan fase. Untuk pilot, pilih pasangan pendek dalam jangkauan 2.048 token attention lokal. Uji jarak lebih jauh terpisah melalui layer global.

**Uji penerimaan:** untuk `seq_len=4096`, buffer 3.900 dan pasangan 300 token, hasil pertama `NeedFiller`; setelah 196 token filler dan pop, seluruh 300 token masuk sequence berikutnya. Uji juga tepat 4.096, 4.097, Unicode multibyte dan dokumen yang melampaui batas byte namun muat dalam token.

## 4. P2 — QA, scheduler 5D dan long context

**Baru:** `scripts/build_crosslingual_qa.py`. Gunakan fakta train di luar benchmark, template yang ditinjau penutur dan bukti dari sumber yang dapat dilacak. Format `bukti A → pertanyaan B → jawaban B`. Validasi nilai, unit dan entitas terhadap bukti. Mulai dengan causal loss biasa; uji mask khusus jawaban sebagai eksperimen terpisah. Jangan memakai keberhasilan QA dengan bukti sebagai skor transfer closed-book.

**Baru:** `llm_data_pipeline/mixing/crosslingual.py` dan `llm_data_pipeline/configs/clkt_180b.json`, `clkt_220b.json`. Buat manifest per fase yang dibaca `PretrainDataset` saat pergantian stage. Pertahankan jalur lama bila manifest tidak diberikan. Contoh konfigurasi kandidat 180B:

```json
{"total_tokens":180000000000,"alignment_pct":10,"phase_pct":[65,15,8,6,4,2],"context":[4096,8192,16384,32768,65536,131072],"seed":42}
```

1. Hitung `phase_tokens = total_tokens * phase_pct[i] // 100`, lalu `alignment_tokens = phase_tokens * alignment_pct // 100`. Contoh fase 4K: 11.7B dari 117B untuk 180B, 14.3B dari 143B untuk 220B. Gunakan 5% untuk kontrol.
2. Distribusikan kuota ke domain, tugas dan arah yang punya data berkualitas. Terapkan batas pengulangan per `group_id`. Jangan memaksa setiap sel terisi. Laporkan arah kosong dan redistribusi yang dipilih.
3. Integrasikan dengan `target_ctx_tier_weights()` agar tier dokumen tetap sesuai fase. Jangan mengalikan bobot panjang dua kali. Pada mode tanpa `code/` atau `math/`, periksa jalur fallback karena `TW_W_*` dapat diabaikan.
4. Di `transformer/pretrain_dataset.cpp`, perluas pencatatan `delivered_` dengan `(phase, domain, src, tgt, task)`. Simpan token non-padding, target loss, pasangan utuh, pengulangan, penolakan dan defisit. Agregasikan antarrank, simpan penghitung dan state RNG ke checkpoint. Satu token hanya punya satu pos anggaran.
5. Uji 4K dulu. Pada 8K–128K, tempatkan bukti pada awal/tengah/akhir dokumen dan variasikan jaraknya dari pertanyaan. Catat panjang setelah tokenisasi dan pastikan bukti tidak terpotong. Bandingkan dengan kontrol bukti dihapus atau ditukar.

## 5. Urutan verifikasi dan keputusan

Contoh CLI yang perlu disediakan setelah implementasi, dijalankan dari root repo:

```bash
python3 scripts/build_crosslingual_holdout.py --seed 42 --out eval_data/clkt --train-out data/clkt/train
python3 scripts/audit_crosslingual_leakage.py --corpus data/clkt/train --probes eval_data/clkt/probes.jsonl --unseen eval_data/clkt/unseen.jsonl
python3 scripts/eval_crosslingual_transfer.py --checkpoint "$CHECKPOINT" --probes eval_data/clkt/probes.jsonl --unseen eval_data/clkt/unseen.jsonl --out results/clkt/baseline
```

| Tahap | Syarat selesai |
|---|---|
| P0: baseline | Uji fixture di `scripts/test_crosslingual_transfer.py` (baru), termasuk kebocoran alias, kontrol negatif, 30 arah dan denominator nol. Ulangi audit pada seluruh corpus final. Verifikasi jumlah paparan aktual sebelum menafsirkan skor. |
| P1: pasangan | Uji packer C++ pada batas sequence. Bandingkan teks sama dalam susunan tidak berpasangan vs pasangan utuh, kemudian urutan EN-first vs dua arah. Kendalikan jumlah token dan paparan fakta. |
| P2: anggaran | Bandingkan 5% vs 10% pada pilot berskala kecil dengan seed berpasangan. Catat akurasi monolingual, domain, kepatuhan bahasa, transfer, throughput dan biaya. Pilih 180B atau 220B berdasarkan manfaat tambahan, bukan ukuran saja. |
| P3: opsional | Pertimbangkan adaptive loss atau contrastive auxiliary loss hanya bila pilot memperlihatkan masalah tersisa. Tentukan batas regresi sebelum eksperimen dan validasi pada test set terpisah dari tuning. |
