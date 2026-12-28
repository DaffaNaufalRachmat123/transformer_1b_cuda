# Cross-lingual knowledge transfer — rencana eksekusi P0–P5

**Tujuan:** fakta hanya muncul dalam bahasa A saat training. Tanpa dokumen, retrieval atau riwayat percakapan, model menjawab fakta itu dengan benar dalam bahasa B. Uji semua 30 arah EN/JA/ID/KO/ZH/AR, termasuk 20 arah tanpa EN. Terjemahan dan QA dengan bukti adalah diagnostik terpisah.

Dasar: audit ulang `506ce96` pada `main`. [Audit dan contoh kode](CROSS_LINGUAL.md) · [Anggaran 180B/220B](5D_PLAN.md). Ini rencana implementasi; nama berkas bertanda **baru** dan opsi CLI yang diusulkan belum tersedia. P0–P5 adalah tahapan rekayasa. Masing-masing berbeda dari enam fase panjang konteks 4K–128K.

**Panduan pengerjaan:** setiap fase di bawah memiliki tabel lokasi kode. `L` = nomor baris 1-based, inklusif, pada [snapshot 506ce96](https://github.com/DaffaNaufalRachmat123/transformer_1b_cuda/tree/506ce96). Nomor menunjukkan kode sebelum perubahan, bukan instruksi mengganti seluruh rentang. Setelah edit, cari nama fungsi atau ekspresi yang disebut. Untuk file **baru**, mulai di L1; nomor lain pada baris yang sama menunjuk pemanggil atau referensi yang sudah ada. `Rujuk` berarti baca/gunakan ulang, bukan harus mengubahnya. Jalankan misalnya `git show 506ce96:transformer/train_cuda.cu | nl -ba | sed -n '2246,2310p'` untuk melihat nomor asli.

**Lompat ke peta kode:** [P0](#map-p0) · [P1](#map-p1) · [P2](#map-p2) · [P3](#map-p3) · [P4](#map-p4) · [P5](#map-p5). Setiap ID dapat dipakai sebagai satu butir review. Kolom terakhir adalah hasil yang perlu dibuktikan sebelum menandai butir selesai.

| Fase | Hasil yang harus tersedia | Dependensi |
|---|---|---|
| P0 | Kontrak data, anggaran dan baseline teknis yang dapat diulang | Repo dan sampel lokal |
| P1 | Benchmark closed-book, kontrol kebocoran dan skor baseline | P0; checkpoint untuk skor nyata |
| P2 | Pasangan tervalidasi dan manifest arah setelah cleaning | P0; gunakan split P1 sebelum ekspor |
| P3 | Pasangan utuh sampai ke attention dan loss | P2; GPU untuk uji integrasi |
| P4 | Scheduler 5D, resume dan pilot kausal pada 4K | P1–P3 |
| P5 | Validasi skala, QA/SFT dan keputusan 180B atau 220B | Pilot P4 lulus |

**Jalur kritis:** P0 → P1 dan P2 dapat dikembangkan paralel setelah skema dibekukan → P3 → P4 → P5. P2 tidak boleh menerbitkan data sebelum audit P1. Jika belum ada checkpoint dengan riwayat paparan yang dapat dibuktikan, kumpulkan baseline terkontrol pada run kontrol P4, sebelum menilai kandidat. Jangan memakai skor checkpoint lama sebagai bukti transfer fakta baru.

## Hasil pemeriksaan ulang

Inventaris 608 berkas terlacak pada revisi audit. Jalur yang diperiksa: builder, scrubber, pipeline Python, BPE, loader C++, training CUDA, SFT, peluncur, evaluasi, sampel dan konfigurasi. Tidak ada korpus produksi, binary training/inferensi atau checkpoint di lokasi default pada saat audit. Angka berikut bukan hasil training.

| Bukti | Dampak untuk implementasi |
|---|---|
| `python3 -B scripts/preflight_pretrain.py --data_dir sample_data_10mb --arch_config config_1b_128k.json` → `PREFLIGHT OK`; round-trip enam bahasa lulus. | Sampel hanya untuk uji jalur. Peringatan pengulangan muncul karena dihitung terhadap target sekitar 180B. `mixed` diperkirakan 5,1% pada sampel; itu bukan paparan alignment. |
| `vocab_10/vocab.txt` dan `bpe/bpe_tokenizer.h`: ID 11–14 untuk ID/EN/JA/KO. `[ZH]` dan `[AR]` bukan bagian dari 16 special token. | Pertahankan ID checkpoint. Verifikasi urutan ID aktual melalui encoder runtime, bukan hanya round-trip teks. |
| `scripts/build_mixed_bucket.py` punya EN↔JA; `build_crosslingual_bridges_6lang.py` memulai MDN/Wiki dari EN. Sampel `mixed/parallel_6lang.txt` juga memuat target EN. | Tidak semua sumber EN-first. Ukur arah per record; hitungan tag saja tidak cukup. |
| `scripts/clean_dedup_corpus_180b.py::scrub_parallel_doc()` mengembalikan `None` bila pasangan lolos kurang dari dua; regex tag awal hanya menangkap bentuk `<\|lang_*\|>`. | Jika dipakai pada record tunggal, pasangan valid bisa hilang. Jangan lewatkan anchor atau artikel sebanding ke scrubber khusus terjemahan. |
| `llm_data_pipeline/pipeline_runner.py` memiliki mixing, packing dan deteksi n-gram; tanpa cache benchmark pemeriksaan kontaminasi dilewati. `train_pretrain_cuda` menggunakan `PretrainDataset` langsung. | Integrasikan manifest di jalur C++ yang mengonsumsi data. Perubahan YAML Python saja tidak mengubah batch CUDA. |
| `transformer/train_cuda.cu`: `g_doc_mask=true`; `tok.encode(text,true,true)` membungkus setiap potongan. `pretrain_dataset.h` menetapkan `max_doc_bytes=8192`. | Dua potongan di sequence yang sama bisa mendapat `doc_id` berbeda. Uji mask, bukan hanya jumlah pasangan di file. |
| `g_tokens_processed` bertambah menurut microbatch × B × S × world; `micro_tok_count` hanya menghitung target loss valid. Resume membentuk ulang seed berdasarkan token, step dan rank. | Pisahkan slot, paparan non-PAD dan target loss. Seed baru tidak memulihkan posisi pasangan atau anggaran terpakai. |
| `eval_data/ntp_6lang_domains.jsonl`: 42 soal, 7 per bahasa; 36 prompt dasar dan 6 needle. `scripts/eval_ntp_phase.py` membatasi filler dalam karakter dan mengirim `--prompt` lewat argumen proses. | NTP tidak mengukur 30 arah atau membuktikan 128K token efektif. Pertahankan sebagai pembanding. |

## P0 — Bekukan kontrak dan baseline teknis

**Tujuan:** semua komponen menggunakan identitas fakta, tokenizer, satuan anggaran dan jadwal yang sama.

- [ ] **Baru** `llm_data_pipeline/common/clkt_schema.py`: pisahkan `fact_id` (entitas, properti, nilai dan qualifier), `group_id` (semua versi terkait), `record_id` (satu rendering). Simpan `source_id`, lisensi, `domain`, `task`, `split`, `src_lang`, `tgt_lang`, `quality`, panjang token, hash isi dan versi tokenizer. Record monolingual boleh tanpa target.
- [ ] **Baru** `scripts/inspect_clkt.py`: perluas pendekatan `scripts/inspect_full_3d_matrix.py` untuk mencatat token unik, arah, bucket panjang aktual, domain, tugas, duplikasi dan record tanpa sumber teridentifikasi. Bedakan `unknown` dari nol. Jangan menebak arah dari nama folder `mixed`.
- [ ] `scripts/preflight_pretrain.py` dan `bpe/bpe_tokenizer.{h,cpp}`: buat fixture enam tag, pasangan multibyte, sentinel BOS/END/PAD dan `<|translate|>`. Bandingkan ID Python dan C++ dengan `vocab_10`. Catat hash vocab/merges, revisi, CLI, override `TW_W_*` dan seed pada `results/clkt/<run>/run.json`.
- [ ] Tetapkan `slot_tokens` untuk kapasitas komputasi, `exposure_tokens` untuk ID input non-PAD termasuk marker, `loss_tokens` untuk target yang lolos mask. Anggaran 5D memakai `exposure_tokens`. Rekam ketiganya tanpa mengubah arti counter checkpoint lama.

**Lulus:** hasil inventaris deterministik untuk input dan seed yang sama; enam tag dikenali tanpa ID baru; setiap record terhitung tepat sekali atau tercantum di karantina. Simpan snapshot konfigurasi awal dan hasil preflight. Bila ada perbedaan tokenizer, tahan ekspor.

<a id="map-p0"></a>

### P0 — Peta kode dan urutan perubahan

| ID | Lokasi dan titik masuk | Implementasi dan verifikasi |
|---|---|---|
| P0.01 | **Baru** `llm_data_pipeline/common/clkt_schema.py:L1`; rujuk `scripts/build_facts_holdout.py:L47–62` (`parse_tsv`) dan `scripts/inspect_full_3d_matrix.py:L96–167` (`classify_txt_doc`) | Definisikan `FactKey`, `RecordMeta`, `Exposure` dan `validate_record()`. Normalisasi Unicode NFC, kode bahasa dan qualifier; ID fakta tidak bergantung pada bahasa. Gunakan serialisasi stabil, bukan `hash()` Python. Uji dua alias menghasilkan satu fakta, dua tahun berbeda menghasilkan dua fakta. |
| P0.02 | **Baru** `scripts/inspect_clkt.py:L1`; rujuk `scripts/inspect_full_3d_matrix.py:L271–335` (`scan_all_prepared_txt`) dan `L345–588` (`main`) | Implementasikan `iter_records() → classify_relation() → aggregate()`. Baca bertahap, pertahankan offset byte, periksa duplikat `record_id` dan kelompok, bedakan label eksplisit dari prediksi. Keluarkan `inventory.json`, `directions.csv`, `quarantine.jsonl`; jumlah diterima + ditolak harus sama dengan input. |
| P0.03 | `scripts/preflight_pretrain.py:L133–150` parser, `L163–210` validasi tokenizer; `scripts/bpe_reference.py:L173–221` (`encode`, `decode`) | Tambahkan opsi `--clkt_manifest` dan fixture enam tag, marker terjemahan, baris kosong, spasi dan karakter multibyte. Bandingkan ID dengan dan tanpa BOS/END. Untuk tes marker, gunakan `skip_special=False`. Perbedaan harus menghasilkan exit nonzero, bukan hanya warning. |
| P0.04 | `tools/dataset_check.cpp:L29–44,70–91` (`main`); rujuk `bpe/bpe_tokenizer.h:L49–67,262–273`, `bpe/bpe_tokenizer.cpp:L1619–1653,1840–1868`, `vocab_10/vocab.txt:L1–16` | Ekspor vektor ID runtime untuk fixture P0.03. Cocokkan `vocab_10` dengan binary. Pastikan `[ZH]`/`[AR]` dapat diurai sebagai penanda teks walau multi-token. Jangan mengalokasikan ID 16/17 sebagai token baru. |
| P0.05 | `scripts/preflight_pretrain.py:L215–238,305–326` (`main`), `scripts/train_pipeline.py:L108–159` (`build_pretrain_cmd`), `L423–451` dispatch | Sebelum menjalankan proses, tulis `run.json`: revisi, hash corpus/manifest, vocab, merges, konfigurasi, seed, world size, CLI efektif dan hanya override `TW_W_*` yang relevan. Tandai estimasi byte terpisah dari hitungan tokenizer. Uji dua invokasi identik memiliki fingerprint konfigurasi sama. |
| P0.06 | Rujuk `transformer/pretrain_dataset.h:L304–314,442–445`, `transformer/train_cuda.cu:L2236–2294,2707–2708` | Bekukan nama dan satuan counter di skema. Fixture `[BOS,A,END,PAD]` memberi 4 slot, 3 paparan, 2 target valid. Counter runtime diimplementasikan pada P3.07/P4.06. |

## P1 — Benchmark dan isolasi fakta

**Tujuan:** pisahkan kegagalan mempelajari fakta, kegagalan transfer, dan salah bahasa jawaban.

- [ ] **Baru** `scripts/build_crosslingual_holdout.py`: buat fixture manual berisi fakta rekaan unik, lalu perluas dengan fakta terverifikasi. Bagi per kelompok sebelum rendering. Setiap fakta uji terpapar hanya sebagai pernyataan dalam satu bahasa. Buat enam pertanyaan, alias jawaban, kontrol tak pernah dilatih, split development dan test terkunci. Simpan probe di `eval_data/clkt/` di luar `corpus_root`.
- [ ] **Baru** `scripts/audit_crosslingual_leakage.py`: cek ID, alias, angka, tanggal, unit, parafrasa dan pertanyaan dari builder hingga shard final termasuk SFT. Terapkan di `build_fact_injection_corpus.py`, builder bridge, dan preflight. Integrasikan n-gram yang ada sebagai pemeriksaan tambahan. Gagalkan mode CLKT bila manifest wajib hilang, pemindaian dilewati atau masih ada kandidat belum diputuskan.
- [ ] **Baru** `scripts/eval_crosslingual_transfer.py`: gunakan adapter `eval_ntp_phase.py::run_infer_one` dan normalisasi `eval_facts.py`. Satu konteks baru per prompt. Nilai `correct`, `lang_ok`, dan keberhasilan gabungan. Minta kalimat penuh untuk tes bahasa; ukur completion base model terpisah dari instruksi SFT.
- [ ] **Baru** `scripts/test_crosslingual_transfer.py`: uji alias lintas aksara, sumber salah, kebocoran dari terjemahan, nol penyebut, timeout, dan pertanyaan yang jawabannya muncul di prompt. Simpan `predictions.jsonl`, `matrix.csv`, `report.md` per run. Error inferensi tidak boleh hilang dari laporan.

**Metrik:** `transfer(A→B) = benar A dan B / benar A`. Laporkan juga akurasi A, akurasi B tanpa syarat, jawaban benar dalam bahasa B, jumlah fakta, arah terlemah, makro non-EN, domain dan interval bootstrap per kelompok fakta. Gunakan irisan fakta yang dikuasai kedua model untuk perbandingan tambahan.

**Lulus:** tepat 30 baris arah; fixture 6 benar bersama dari 8 benar sumber → 75%; penyebut nol → N/A. Tidak ada fakta kontrol yang terpapar, kebocoran terkonfirmasi atau kasus belum ditinjau. Verifikasi paparan aktual melalui P3 sebelum memakai skor untuk keputusan. N/A bukan bukti keberhasilan.

<a id="map-p1"></a>

### P1 — Peta kode dan urutan perubahan

| ID | Lokasi dan titik masuk | Implementasi dan verifikasi |
|---|---|---|
| P1.01 | **Baru** `scripts/build_crosslingual_holdout.py:L1`; rujuk `scripts/build_facts_holdout.py:L47–62,91–106,109–154,163–190` | Gunakan parser lama, lalu `group_facts() → assign_source() → write_splits()`. Kunci satu bahasa paparan per fakta sebelum membuat variasi teks. Pisahkan fakta development, test, kontrol negatif dan train umum menurut grup; jangan menimpa holdout QID/properti lama. Cek seed konsisten meskipun urutan input berubah. |
| P1.02 | `scripts/build_fact_injection_corpus.py:L406–447` (`load_aliases`, `load_facts`), `L485–504` (`render`), `L507–523,542–598` (`main`) | Baca manifest sebelum loop bahasa. Keluarkan fakta probe dari semua pool termasuk distractor dan contoh kontras. Tulis pernyataan `source_only` lewat jalur khusus tepat dalam bahasa sumber; tanpa pertanyaan. Pastikan tidak memanggil template yang belum ada untuk KO/ZH/AR. Uji semua keluaran, bukan hanya `facts_en.txt`. |
| P1.03 | **Baru** `scripts/audit_crosslingual_leakage.py:L1`; rujuk `llm_data_pipeline/contamination/ngram_detector.py:L50–104,123–128` dan `scripts/clean_dedup_corpus_180b.py:L532–558,656` | Buat `audit_structured()`, `scan_free_text()`, `verify_exposures()`. Cek `fact_id`, alias+relasi+nilai, tanggal/unit dan n-gram pertanyaan. Izinkan hanya pernyataan sumber yang terdaftar. Hasil ambigu masuk karantina dengan offset dan alasan. Uji kebocoran via angka lokal, alias dan terjemahan, serta kontrol dengan entitas sama tetapi relasi lain. |
| P1.04 | `llm_data_pipeline/pipeline_runner.py:L411–442` (`_run_contamination`, terutama `L425–428`), `scripts/preflight_pretrain.py:L305–326`, `scripts/train_pipeline.py:L427–451` | Panggil auditor setelah cleaning dan sebelum trainer. Bila CLKT aktif, audit hilang, cache wajib kosong, checksum kedaluwarsa atau karantina belum selesai harus memblokir run. Bedakan dependensi audit CLKT dari cache benchmark umum yang bersifat opsional. Uji pemanggilan langsung CLI dan wrapper. |
| P1.05 | **Baru** `scripts/eval_crosslingual_transfer.py:L1`; rujuk `scripts/eval_ntp_phase.py:L60–114` (`run_infer_one`), `tools/infer.cpp:L556–578` (`build_prompt_ids`, single-shot) | Implementasikan `run_probe()` untuk completion base dan instruksi SFT. Reset KV per soal, tanpa bukti. Simpan `fact_id`, sumber, target, prompt version, checkpoint, keluaran mentah, latency dan status. Timeout wajib tercatat dan bisa diulang tanpa menggandakan baris sukses. Jangan kirim jawaban referensi ke model. |
| P1.06 | `scripts/eval_facts.py:L95–170,190–201,246–340` (`normalize_text`, `value_aliases`, `value_hit`, `subject_binding_ok`); panggil dari evaluator baru P1.05 | Tambahkan normalisasi sesuai kategori dan bahasa. Periksa kecocokan entitas/relasi, bukan substring nilai saja. Pisahkan `lang_ok` dari kebenaran. Angka tanpa kalimat → bahasa tidak dapat dinilai, bukan otomatis benar. Uji teks campuran Han/Kana, Hangul dan angka Arab. |
| P1.07 | `scripts/eval_crosslingual_transfer.py` **baru**, setelah `run_probe()`; rujuk `scripts/eval_ntp_phase.py:L128–168` dan `CROSS_LINGUAL.md` bagian 2.2 | Implementasikan `transfer_matrix()`, `bootstrap_by_group()` dan `write_report()`. Hitung prediksi sumber sekali per fakta, lalu pasangkan dengan lima target. Laporkan arah valid/30, 20 non-EN, `known`, `hits`, `acc_src`, `acc_tgt`, gabungan dan kegagalan inferensi. Jangan memanggil 30 prediksi independen bila enam sudah cukup. |
| P1.08 | **Baru** `scripts/test_crosslingual_transfer.py:L1`; fixture **baru** `eval_data/clkt/fixtures/` | Uji `python3 -m unittest discover -s scripts -p 'test_crosslingual_transfer.py'` setelah implementasi. Sertakan 6/8, hanya target benar, N/A, duplikat, pertanyaan bocor dan timeout. Simpan baseline model terpisah dari hasil fixture. |

## P2 — Bangun alignment terarah dan tahan proses cleaning

**Tujuan:** setiap pasangan yang lolos memiliki provenance dan hubungan semantik yang tepat.

- [ ] `scripts/build_crosslingual_bridges_6lang.py`: aktifkan pemeriksaan denylist pada penulisan, implementasikan `wikidata_anchors`, bedakan `parallel`, `comparable`, `anchor`, `interleaved` dan `qa`. Wikipedia `langlinks` menunjukkan topik terkait, bukan terjemahan. Untuk `parallel`, validasi kesamaan makna, nama, angka dan unit; gunakan LaBSE sebagai filter tambahan.
- [ ] **Baru** `llm_data_pipeline/mixing/crosslingual.py`: pilih satu arah valid per paparan berdasarkan kekurangan kuota; rotasi bahasa awal dengan seed tersimpan. Jangan menghasilkan 30 salinan atau menyimpulkan terjemahan JA→AR hanya karena keduanya terkait EN. Batasi pengulangan `group_id`.
- [ ] Gunakan adapter yang sama untuk `scripts/build_mixed_bucket.py`, `scripts/fill_domain_6lang_gaps.py` dan sumber tambahan `mixed`. Periksa `scripts/clean_dedup_corpus_180b.py`, `scripts/surgical_scrubber_v3.py`, `scripts/build_128k_longctx_corpus.py` agar tag tidak ganda, pasangan tunggal tetap ada dan ID tidak hilang saat penggabungan. Pertahankan aturan lama untuk format legacy.
- [ ] Ekspor teks dan indeks pendamping per shard berisi offset byte awal/akhir, checksum, arah, tugas serta panjang token. Simpan indeks di luar direktori input yang dipindai loader. Audit ulang setelah cleaning dan packing; laporkan jumlah masuk, lolos, ditolak dan alasannya per arah.

**Lulus:** fixture mencakup 30 arah, satu pasangan valid, ZH/AR, artikel non-paralel, duplikat dan entitas lintas aksara. Tidak ada pasangan terbalik lintas split atau record tanpa status. Laporkan arah produksi yang kekurangan data sebagai defisit, bukan membuat pasangan palsu.

<a id="map-p2"></a>

### P2 — Peta kode dan urutan perubahan

| ID | Lokasi dan titik masuk | Implementasi dan verifikasi |
|---|---|---|
| P2.01 | `scripts/build_crosslingual_bridges_6lang.py:L34–49` (`LANG_TAGS`, denylist), `L201–221` (`main`) | Tambahkan mode `wikidata_anchors`, argumen dump lokal dan manifest split. Terapkan `validate_record()` dan audit suite pada jalur tulis nyata, bukan sekadar `--dry_run`. Uji setiap mode dan `all`; input wajib tidak ada harus menghasilkan pesan jelas. |
| P2.02 | File builder P2.01 `L69–135` (`build_mdn_parallel`, khususnya `L118–130`), `L156–198` (`build_wiki_qid_bridges`, `L184–193`) | Kumpulkan teks per bahasa sebelum merender. MDN: pertahankan slug, revisi dan bagian dokumen. Wiki: gunakan `comparable`, simpan identitas artikel, verifikasi QID bila tersedia. Tambahkan `build_wikidata_anchors()` sebelum `main` di L201. Alias sama tanpa QID valid tidak boleh digabung otomatis. |
| P2.03 | `scripts/filter_parallel_labse.py:L38–57,90–110` (`main`, `flush`) | Simpan skor dan hasil validasi per arah ke metadata. Kalibrasi threshold dengan sampel manusia tiap pasangan; jangan menolak seluruh bahasa memakai satu ambang tanpa pengukuran. Uji contoh dengan makna mirip tetapi angka berbeda harus dikarantina. |
| P2.04 | **Baru** `llm_data_pipeline/mixing/crosslingual.py:L1`; hubungkan ke `scripts/build_mixed_bucket.py:L58–91,94–138` dan builder P2.02 | Buat `valid_edges()`, `choose_edge()`, `render_pair()` dan rotasi urutan. Untuk `parallel` pilih hanya edge tervalidasi. Pisahkan tugas non-terjemahan. Simpan seed dan batas pengulangan. Uji arah tanpa data → defisit, tidak membuat pasangan semu. |
| P2.05 | `scripts/fill_domain_6lang_gaps.py:L63–68,380–476,482–584` (khusus `L440–458,548–569`), `scripts/build_mixed_bucket.py:L119–120` | Satukan registry tag dan adapter. Ganti penyusunan teks langsung dengan record terstruktur sebelum ekspor; catat arah eksplisit EN↔JA yang sudah ada. Bandingkan jumlah grup dan arah sebelum/sesudah, bukan hanya ukuran file. |
| P2.06 | `scripts/clean_dedup_corpus_180b.py:L409–462` (`scrub_parallel_doc`), `L752–758,804–820`; `scripts/surgical_scrubber_v3.py:L169–218,241` | Untuk mode record tunggal, terima satu pasangan valid. Kenali `[ZH]` dan `[AR]` sebelum deteksi atau stripping; pisahkan blok multibahasa dengan parser, bukan satu `split` untuk seluruh artikel. Jangan kirim `anchor` dan `comparable` ke filter terjemahan. Uji dua kali cleaning menghasilkan output sama. |
| P2.07 | `scripts/build_128k_longctx_corpus.py:L237–299` (`pack_fresh_text_files_to_128k`), `L440–447` (`mixed`); `llm_data_pipeline/pipeline_runner.py:L502–538` | Tambahkan `write_indexed_shard()` di modul P2.04. Hitung offset pada byte UTF-8 final sesudah normalisasi newline, lalu hash. Untuk grup berbeda pertahankan batas dokumen. Ekspor indeks di luar folder data; loader membuka lewat path manifest. Verifikasi seek acak merekonstruksi isi dan ID persis. |
| P2.08 | **Baru** `scripts/test_clkt_builders.py:L1`; panggil auditor P1.03 sesudah ekspor P2.07 | Uji offline dengan fixture MDN, Wiki, QID, ZH/AR, satu pasangan dan arah balik lintas split. Bandingkan `input = accepted + rejected + quarantined` pada level record sebelum sampling. Gagalkan publikasi bila hash atau split salah. |

## P3 — Pertahankan pasangan sampai attention dan loss

**Tujuan:** target B dapat melihat sumber A tanpa membuka akses ke dokumen lain.

- [ ] `transformer/pretrain_dataset.{h,cpp}`: tambahkan mode opsional berbasis manifest. Di `load_shard()` gunakan offset record utuh, bukan random seek ke tengah pasangan atau pemotongan per 8.192 byte. Encode A dan B sekali sebagai satu dokumen. Terapkan mekanisme `Added`, `NeedFiller`, `TooLong` pada [contoh packer](CROSS_LINGUAL.md). Jangan nonaktifkan `doc_mask`.
- [ ] Jika tidak muat, isi sisa dengan dokumen independen atau PAD bermask lalu coba lagi. Untuk record terlalu panjang, segmentasi ulang bagian terkait atau pindahkan ke tier lebih panjang. Cegah retry tak terbatas. Jangan bungkus sumber dan target terpisah dengan BOS/END.
- [ ] `transformer/train_cuda.cu`: ikuti `record_id`, rentang token, `doc_id`, mask dan metadata arah sepanjang shuffle → `next_batch()` → microbatch. Catat pasangan dikonsumsi dan pasangan yang ikut update berhasil secara terpisah; jangan menghitung prefetch sebagai paparan. Rekonsiliasi token per rank.
- [ ] **Baru** `tools/test_clkt_packer.cpp` dan target `CMakeLists.txt`: uji 3.900 + 300 pada 4K, tepat 4.096, 4.097, teks lebih dari 8.192 byte yang muat dalam token, akhir shard, pergantian fase dan posisi lintas batas SWA. Verifikasi satu `doc_id`, posisi tidak reset dan loss target aktif. Uji GPU kecil dengan sumber benar vs sumber ditukar dan dokumen tetangga diubah.

**Lulus:** seluruh pasangan yang diterima fixture utuh, tidak ada percampuran antar-dokumen lewat mask, PAD tidak ikut loss, semua penolakan tercatat, dan jalur tanpa manifest tetap lolos smoke test. Tahan pilot bila log metadata tidak cocok dengan batch yang benar-benar diterima.

<a id="map-p3"></a>

### P3 — Peta kode dan urutan perubahan

| ID | Lokasi dan titik masuk | Implementasi dan verifikasi |
|---|---|---|
| P3.01 | `transformer/pretrain_dataset.h:L202–213` (`CorpusFile`), `L230–266` (`PretrainDatasetConfig`), `L277–287` (`Shard`), `L304–314` (`next_batch`) | Tambahkan `manifest_path`, referensi indeks file, `PairSpan{record_id,begin,target_begin,end}` dengan interval `[begin,end)` dan daftar span per sequence. Sediakan output metadata opsional agar pemanggil lama tetap valid. Uji sequence berisi dua pasangan dan filler. |
| P3.02 | `transformer/pretrain_dataset.cpp:L46–58` (`init`), `L349–495` (`discover_files`), `L664–704` (`load_shard`) | Muat dan validasi indeks sebelum prefetch. Cabangkan input berindeks sebelum random byte seek di L695. Pilih batas record utuh. Tolak offset di luar file, checksum mismatched atau record terpotong; jangan fallback diam-diam ke parser lama. |
| P3.03 | `transformer/pretrain_dataset.cpp:L721–774` (`emit_doc`), `L774–820` (doc/line mode), `L881–892` (`tokenize_line`); `transformer/train_cuda.cu:L1759–1764` | Jalur pasangan harus masuk sebelum split `max_doc_bytes`. Render satu A→B, encode sekali memakai callback asli. Hitung rentang target dari hasil tokenisasi lengkap, bukan panjang karakter. Tolak marker BOS/END internal tak disengaja. Verifikasi hanya satu pembuka/penutup dan target tidak kosong. |
| P3.04 | `transformer/pretrain_dataset.h:L475–497` (`TokenPacker`), `transformer/pretrain_dataset.cpp:L910–932` (`feed`, `pop_sequence`); integrasi di `L763–770` | Tambahkan `try_feed_pair()` sesuai contoh audit. `NeedFiller` tidak boleh mengubah buffer pasangan; `TooLong` diarahkan ke tier lain. Geser span saat pop, reset metadata saat buffer dibersihkan. Uji buffer 3.900 + pasangan 300, filler 196 lalu retry; tidak ada duplikat. |
| P3.05 | `transformer/pretrain_dataset.cpp:L865–875` shuffle, `L85–170` (`next_batch`, terutama `L137,163–167`); header `L419–445` (`ActiveShard`) | Gunakan indeks shuffle yang sama untuk token dan span. Terapkan offset start pada keduanya. Salin metadata sebelum posisi maju. Bedakan record dilewati dengan record terkonsumsi. Uji pencocokan hash token terhadap `record_id` setelah beberapa shard dan partial batch. |
| P3.06 | `transformer/train_cuda.cu:L118,1099–1100,2246–2310` (`g_doc_mask`, `doc_ids_cpu`, `pos_ids_cpu`, `mask_cpu`, `dims`) | Di mode debug, periksa `doc_id[begin] == doc_id[end-1]`, tidak ada reset posisi dalam pasangan, `mask[target_begin-1]` aktif karena label digeser satu, PAD dan transisi antardokumen bermask nol. Periksa tensor ID diteruskan ke GPU. Jangan mematikan isolasi dokumen untuk meloloskan tes. |
| P3.07 | `transformer/train_cuda.cu:L2236–2249,2283–2294,2400–2419,2440–2454,2618–2625,2707–2708` | Akumulasi `read`, `exposed`, `loss`, `pair_complete` per microbatch. Pisahkan status EOF, skip dan overflow dari update berhasil. Commit penghitung sukses hanya setelah keputusan optimizer seluruh rank. Jangan mengubah normalisasi gradient lama menggunakan slot. Uji skip satu step dan batch terakhir parsial. |
| P3.08 | **Baru** `tools/test_clkt_packer.cpp:L1`; `CMakeLists.txt:L86–98,154–160` (`transformer_core`, contoh `dataset_check`), `tools/dataset_check.cpp:L70–91` | Daftarkan target `test_clkt_packer` sesudah `dataset_check`. Jalankan `cmake --build build --target dataset_check test_clkt_packer` lalu `./build/test_clkt_packer` pada build terkonfigurasi. Uji juga jalur legacy; tes GPU terpisah memeriksa mask dan perubahan logit bila hanya dokumen tetangga diganti dalam toleransi numerik. |

## P4 — Scheduler 5D dan pilot terkontrol 4K

**Tujuan:** ukur dampak pasangan, arah dan kuota tanpa mengubah semuanya sekaligus.

- [ ] **Baru** `llm_data_pipeline/configs/clkt_{180b,220b}.json` dan `scripts/compile_clkt_plan.py`: hasilkan manifest integer dan `--curriculum` eksplisit dari satu sumber. Petakan 10 kelompok masterplan ke empat pos anggaran dan bucket runtime; jangan samakan `mixed` dengan alignment. Sediakan opsi pilot berskala kecil.
- [ ] `scripts/run_1b_opt.sh`, `scripts/train_pipeline.py`, `scripts/preflight_pretrain.py`: samakan `--max_tokens`, WSD, jadwal, corpus, direktori checkpoint dan opsi manifest. Wrapper Python mengirim default 180B; tolak konflik untuk 220B. Jangan menimpa preset lama. Cegah resume otomatis dari eksperimen lain.
- [ ] `transformer/pretrain_dataset.cpp` dan `transformer/train_cuda.cu`: hitung kuota token per fase → domain → arah/tugas → panjang yang layak. Gunakan `target_ctx_tier_weights()` sekali. Pertahankan jadwal lama bila CLKT mati. Untuk CLKT, jadikan paparan non-PAD global dasar transisi fase dan anggaran; selaraskan jadwal LR. Simpan versi manifest, RNG, kursor, sisa packer, kuota dan world size bersama checkpoint. Cegah penghitungan ganda setelah resume.

| Jadwal (miliar token) | 4K | 8K | 16K | 32K | 64K | 128K | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| `compute_phases()` preset `180b_128k` saat audit | 120 | 20 | 12 | 10 | 9 | 9 | 180 |
| Kandidat 5D 180B | 117 | 27 | 14.4 | 10.8 | 7.2 | 3.6 | 180 |
| Kandidat 5D 220B | 143 | 33 | 17.6 | 13.2 | 8.8 | 4.4 | 220 |

**Urutan pilot:** gunakan tokenizer, inisialisasi berpasangan, jumlah token, fakta sumber dan konteks 4K yang sama. Ulangi dengan seed berbeda. Jangan mengubah jadwal konteks pada perbandingan alignment.

| Run | Perubahan yang diuji | Pembanding |
|---|---|---|
| A | Teks sama, sumber dan target dipisah menjadi dokumen independen | Kontrol paparan tanpa akses lintas dokumen |
| B | Teks berpasangan utuh, urutan konvensional, 5% | B − A: manfaat pasangan |
| C | Pasangan utuh, arah dirotasi, 5% | C − B: manfaat variasi arah |
| D | Sama dengan C, 10% menggantikan 5 poin general | D − C: pertukaran alignment vs general |

**Lulus teknis:** dry-run kedua anggaran tepat; rekonsiliasi DDP dan resume dibanding run tak terputus pada konfigurasi sama; selisih akhir fase maksimal satu langkah global dan terbawa ke fase berikutnya. Laporkan kekurangan data dan rasio pengulangan. **Lulus kualitas:** baseline valid, kontrol negatif tidak menunjukkan kebocoran, perbaikan transfer konsisten dan kemampuan sumber tidak runtuh. Bila semua penyebut kecil, tingkatkan cakupan fakta sumber sebelum menilai rasio.

<a id="map-p4"></a>

### P4 — Peta kode dan urutan perubahan

| ID | Lokasi dan titik masuk | Implementasi dan verifikasi |
|---|---|---|
| P4.01 | **Baru** `llm_data_pipeline/configs/clkt_180b.json:L1`, `llm_data_pipeline/configs/clkt_220b.json:L1`, `scripts/compile_clkt_plan.py:L1`; rujuk `transformer/train_cuda.cu:L378–448` (`compute_phases`) | Buat `validate_plan()`, `allocate_integer_tokens()`, `emit_curriculum()`. Gunakan token integer, distribusikan sisa pembulatan deterministik, keluarkan `seq:tokens@theta` per fase. Ambil theta preset L398–403 sebagai baseline eksplisit. Uji total tabel di atas, 5% = 9B/11B dan 10% = 18B/22B. |
| P4.02 | `scripts/run_1b_opt.sh:L167–204,208` (`pretrain180b_128k`), `scripts/train_pipeline.py:L108–159,303–304,319–331,423–455` | Tambahkan mode CLKT terpisah, `--clkt_manifest` dan `--dry_run`. Kirim budget, curriculum, arch, WSD, vocab dan path output konsisten. Jangan memakai default 180B untuk plan 220B. Cek `stage_already_done` berdasarkan fingerprint, bukan nama checkpoint saja. Bandingkan argv launcher shell dan Python. |
| P4.03 | `transformer/train_cuda.cu:L106–118,1061–1063,1092,1146–1156,1692–1718,1739–1764` | Tambahkan parsing, help dan validasi manifest sebelum `dataset.init()`. Untuk mode baru, tolak perbedaan jumlah fase, batas konteks, `--max_tokens`, vocab, input atau plan. Uji preset lama tetap memiliki 120B pada 4K, kandidat 180B memiliki 117B. |
| P4.04 | `transformer/pretrain_dataset.h:L85–136` (`lang_sample_weight`); `transformer/pretrain_dataset.cpp:L294–347,529–641` (`target_ctx_tier_weights`, `rebuild_distribution`, `update_lang_weights`) | Gunakan target paparan per sel dan sisa kuota, bukan bobot sama untuk semua `mixed`. Normalisasi pada sel tersedia, kenakan batas pengulangan, catat kekurangan. Pastikan tier hanya diterapkan satu kali. Uji corpus tanpa code/math dan override `TW_W_*`; konflik eksplisit harus dilaporkan. |
| P4.05 | `transformer/pretrain_dataset.h:L324–358,367–391` (`set_stage_idx`, `set_seq_len`, `flush_ready_shards`), `transformer/pretrain_dataset.cpp:L59–84,642–676`, `transformer/train_cuda.cu:L2036–2043,2150–2182` | Ganti fase pada batas step. Beri shard nomor generasi, hentikan atau sinkronkan prefetch, invalidasi shard lama dan terapkan kuota baru sebelum membaca batch. Cegah double-count sisa pasangan dan deadlock saat antrean penuh. Uji dua fase dengan `seq_len` sama tetapi kuota berbeda. |
| P4.06 | `cuda/cuda_ddp.h:L361–385` (helper scalar float), `transformer/train_cuda.cu:L2405–2410,2532–2540,2707–2708,2736–2776` | Tambahkan reduksi integer 64-bit untuk delta counter CLKT; jangan jumlahkan total 180B sebagai float. Sinkronkan urutan kolektif seluruh rank; gunakan jalur lokal bila satu GPU. Jangan ubah allreduce loss lama. Uji jumlah > 2²⁴, dua rank dengan padding berbeda dan satu rank EOF. |
| P4.07 | `transformer/train_cuda.cu:L482–509,1686–1710,2036–2038,2199–2206,2713–2724,2742–2751` | Tambahkan `budget_progress()` memilih counter non-PAD untuk mode baru. Gunakan fungsi yang sama untuk stop, lookup fase, WSD, milestone, ETA dan resume. Simpan slot lama untuk throughput. Uji tepat sebelum, saat dan sesudah batas fase serta overshoot satu step. |
| P4.08 | `transformer/train_cuda.cu:L762–774,877–915` (`save_checkpoint`), `L1435–1483,1560–1567,1747–1759` (restore), `L2066–2070,2790–2791,2827–2828` (pemanggil); `transformer/pretrain_dataset.h:L381–445` | Simpan state sampler per rank berdasarkan step: RNG sampling dan mixing, kursor, kuota terpakai, record pending, antrean yang belum dikonsumsi atau resep replay. Bekukan producer saat snapshot. Tulis state rank dahulu, validasi semua rank, lalu publikasikan commit marker pada rank utama. Restore sebelum prefetch; tolak perubahan world size/manifest yang tidak didukung. Uji crash sebelum marker dan bandingkan 100 ID berikutnya dengan run kontinu. |
| P4.09 | **Baru** `scripts/test_clkt_plan.py:L1`, `scripts/run_clkt_pilot.py:L1`; gunakan `scripts/train_pipeline.py:L66–105,108–159` (`run_stage`, `build_pretrain_cmd`) | Buat run A–D di direktori terpisah, simpan seed, budget pilot dan fingerprint, jalankan P1 pada checkpoint setara. Samakan paparan sumber, termasuk perbedaan jumlah BOS/END pada A dan B. Ekspor selisih B−A, C−B dan D−C berikut interval, defisit dan biaya. |

## P5 — Validasi lintas konteks, SFT dan keputusan skala

**Tujuan:** tentukan konfigurasi paling hemat yang memenuhi target produk.

- [ ] Tambahkan evaluasi CLKT development di checkpoint akhir fase dan final pada `transformer/train_cuda.cu`, berdampingan dengan NTP. Jalankan sekali pada rank utama; propagasikan status ke semua rank. Simpan checkpoint dahulu. Jika evaluasi wajib gagal, hentikan promosi ke fase berikutnya, perbaiki lalu lanjutkan dari checkpoint yang sama. Jangan menganggap exit code gagal sebagai skor nol.
- [ ] Uji bertahap 4K → 8K → 16K → 32K → 64K → 128K dengan `config_1b_128k.json` dan probe VRAM yang tersedia. Untuk closed-book, pertahankan prompt pendek yang sama di setiap checkpoint. Untuk QA dengan bukti, tambahkan input berkas multiline di `tools/infer.cpp`, hitung token runtime, sisakan ruang generasi, variasikan posisi bukti dan uji bukti dihapus/ditukar. Laporkan panjang aktual dan truncation.
- [ ] **Baru** `scripts/build_crosslingual_qa.py`: buat JSONL `text` berformat user/assistant dari fakta train, bukan probe. Manfaatkan `transformer/train_cuda_unified.cu::load_sft_data()` dan `build_assistant_mask()`. Ukur baris terlalu panjang dan mask kosong. Bandingkan base vs sesudah SFT dengan prompt setara; anggaran SFT dilaporkan terpisah dari pretraining. Jangan hitung QA yang sama dua kali.
- [ ] Bekukan kandidat di development sebelum membuka test final. Laporkan 30 arah, non-EN, per domain, akurasi sumber, jawaban benar sekaligus sesuai bahasa, NTP, short-context, throughput, VRAM, biaya dan defisit data. Batasi perbandingan 180B vs 220B dengan pilot skala proporsional terlebih dahulu; checkpoint 180B di tengah jadwal 220B bukan run 180B selesai annealing.

**Ambang awal usulan, tetapkan sebelum pilot:** minimal 100 fakta yang dikuasai per bahasa sumber untuk keputusan akhir; jika kurang, tandai belum konklusif. Gunakan minimal tiga seed pilot dan interval 95% bootstrap berkelompok menurut fakta. Pilih kandidat jika batas bawah selisih keberhasilan gabungan makro terhadap kontrol > 0, transfer kondisional membaik, dan akurasi monolingual maupun makro non-EN tidak turun lebih dari 1 poin persentase. Periksa arah terlemah secara terpisah. Jika 10% tidak unggul, pertahankan 5%; jika tambahan 40B belum didukung manfaat dan ketersediaan data, prioritaskan 180B. Jika pasangan tidak mengungguli kontrol, hentikan perluasan dan periksa P1–P3.

<a id="map-p5"></a>

### P5 — Peta kode dan urutan perubahan

| ID | Lokasi dan titik masuk | Implementasi dan verifikasi |
|---|---|---|
| P5.01 | `transformer/train_cuda.cu:L191,1135,2066–2095,2114–2144,2827–2860` | Tambahkan `run_clkt_eval()` setelah checkpoint siap, di akhir tiap fase dan final. Gunakan model, vocab dan konfigurasi fase yang benar. Bedakan status `passed`, `failed`, `incomplete`. Jalankan evaluasi pada rank utama; semua rank harus mencapai reduksi status sama sebelum lanjut. Uji binary hilang dan timeout tanpa deadlock. |
| P5.02 | `transformer/train_cuda.cu:L877–915,1560–1567,1692–1710,2036–2056,2143–2150` | Tulis status gate `pending` dengan ID checkpoint dan fase yang baru selesai. Setelah sukses tulis hasil atomik. Pada resume, jalankan ulang gate yang belum lulus sebelum fase dihitung dari token; jangan melewati gate hanya karena counter sudah melintasi batas. Simulasikan interupsi sesudah save dan sebelum eval. |
| P5.03 | `tools/infer.cpp:L43–55,431–435,465–483,556–579` (CLI dan `build_prompt_ids`), `L232–249` (pemotongan prompt) | Tambahkan `--prompt_file` UTF-8 multiline dan `--strict_context`; tolak kombinasi dengan `--prompt`/`--stdin`. Hitung panjang sesudah framing dan tokenisasi. Sisakan ruang token jawaban; pada mode ketat, gagal sebelum `prompt_ids.erase()` jika terlalu panjang. Laporkan jumlah token aktual. Uji prompt melebihi batas 1 token. |
| P5.04 | `scripts/eval_ntp_phase.py:L49–57,60–114,190–304` dan evaluator baru P1.05 | Pertahankan NTP asli. Untuk QA CLKT, bangun filler berdasarkan token runtime, bukan karakter. Posisikan bukti pada 10%, 50%, 90% input; catat posisi aktual, panjang, jarak, bahasa bukti/pertanyaan dan apakah terjadi truncation. Bandingkan bukti asli, dihapus dan ditukar. Uji closed-book terpisah tanpa filler. |
| P5.05 | **Baru** `scripts/build_crosslingual_qa.py:L1`; `scripts/train_pipeline.py:L162–210,434–440` (`build_sft_cmd`); rujuk `transformer/train_cuda_unified.cu:L419–441,450–495,1589` | Buat `render_qa()` dengan bukti A dan pertanyaan B pada pesan user, jawaban B pada assistant. Ekspor JSONL field `text` dengan satu END. Audit split sebelum ekspor. Pastikan `build_assistant_mask()` hanya memberi loss kepada keluaran yang dimaksud. Hitung record ditolak akibat panjang/mask, jangan mencampur data test dengan direktori SFT. |
| P5.06 | **Baru** `scripts/report_clkt.py:L1`; gunakan `scripts/eval_ntp_phase.py:L128–168` sebagai contoh format dan `scripts/train_pipeline.py:L451–468` untuk status akhir | Gabungkan berdasarkan `run_id`, checkpoint, versi probe dan `fact_id`. Pisahkan base/SFT, closed-book/QA, development/test. Laporkan paired delta, CI, denominator, makro non-EN, arah terlemah, regresi, GPU-jam dan biaya per kenaikan satu poin. Hentikan perbandingan jika versi test berbeda. |
| P5.07 | **Baru** `results/clkt/<run>/decision.md:L1`, dibuat `scripts/report_clkt.py` sesudah P5.06 | Isi keputusan `GO`, `HOLD` atau `INCONCLUSIVE`, kandidat terpilih, alasan, hash checkpoint, data yang masih kurang dan fase untuk kembali. Uji kasus semua skor naik tetapi kontrol negatif bocor → HOLD; data kurang → INCONCLUSIVE; 10% tidak unggul → pilih 5% hanya bila kontrol kualitas lulus. |

**Hasil akhir:** `results/clkt/<run>/` berisi konfigurasi, hash data, audit paparan, hasil per prediksi, matriks, biaya dan keputusan lanjut/tahan. Contrastive loss dan adaptive reweighting baru dievaluasi bila eksperimen ini menunjukkan masalah yang belum selesai.
