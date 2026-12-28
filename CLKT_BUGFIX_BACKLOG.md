# CLKT — bug dan kekurangan yang masih terbuka

**Inspeksi ulang 28 Desember 2026: tunda benchmark komparatif berbayar.** Ada 12 temuan baru (BUG-19–30): 4 kritis, 5 tinggi, 3 menengah. Jumlah paparan fakta antar-arm berbeda, dan `passed` masih bisa berarti transfer 0%.

**Versi yang diperiksa:** [30250fc](https://github.com/DaffaNaufalRachmat123/transformer_1b_cuda/tree/30250fc) **ditambah perubahan lokal yang belum di-commit**. Commit dokumentasi ini tidak menyertakan kode, harness baru atau regenerasi artefak tersebut. Angka di bawah berasal dari working tree lokal, bukan hasil yang dijamin dapat direproduksi dari `30250fc` saja. Nomor baris baru merujuk pada working tree saat inspeksi. Bagian BUG-01–13 di bawah dipertahankan sebagai riwayat; centang lama hanya berlaku untuk skenario yang diuji.

## Bukti inspeksi ulang

Loader C++ CPU, tokenizer asli 98.304 token, seed 42, batch size 1, 110 batch × 4.096 token per arm. Paparan dihitung dengan mencocokkan dokumen lengkap terhadap 10 fakta sumber. Ini mengukur input loader, bukan update optimizer.

| Arm | Non-PAD | Token fakta sumber | Paparan fakta | Token paired | Paired aktual | Arah paired |
|---|---:|---:|---:|---:|---:|---:|
| A — kontrol terpisah | 449.329 | 426.853 | 20.522 | 0 | 0% | 0 |
| B — konvensional | 449.154 | 426.662 | 20.513 | 22.492 | 5,008% | 5 |
| C — rotasi | 449.303 | 426.816 | 20.520 | 22.487 | 5,005% | 30 |
| D — rotasi | 449.464 | 404.461 | 19.446 | 45.003 | 10,013% | 30 |

- **Lulus lokal:** 440 batch tanpa hang, semua fakta sumber muncul pada setiap arm. Setelah simpan di langkah 10, masing-masing 100 batch berikutnya identik saat replay. C/D mencakup 20 arah non-EN. Ini cakupan data latihan, bukan skor transfer.
- **Regresi lokal:** 21 + 12 tes Python, 3 tes packer C++, syntax `tools/infer.cpp`, preflight A–D seed 42, dry-run 12 kombinasi seed 42–44. Binary inferensi hilang menghasilkan exit 2. Split dev/test terpisah (36/24 pertanyaan, ditambah 12 kontrol).
- **Belum diuji:** build NVCC, optimizer dan inferensi checkpoint nyata, DDP, resume model lintas proses, distribusi produksi 180B/220B dan kualitas 128K. Tidak ada sewa atau biaya GPU. Batas token bukan batas biaya USD; sebelum memakai saldo US$3, hitung waktu build, training, evaluasi, disk dan penghentian instance.

## BUG-14–18 · Blocker integrasi setelah audit awal

Status berikut hanya berlaku untuk implementasi lokal. Verifikasi ulang di checkout bersih setelah kode dan fixture tersedia di Git.

| ID | Masalah dan lokasi | Status lokal dan kriteria penutupan |
|---|---|---|
| BUG-14 | `transformer/pretrain_dataset.cpp` — sisa file pendek dibuang; prefetch mengulang shard kosong tanpa batas. | Pilot CPU lulus: dokumen utuh lintas file, PAD di akhir. Uji juga input tak layak harus berhenti dengan error terbatas dan PAD tidak ikut loss GPU. |
| BUG-15 | `PretrainDataset::init()` — bobot awal `Mixed` nol pada corpus prosa enam bahasa. | Distribusi streaming diperbarui sebelum sampling; pilot memakai jalur terpisah. Uji batch streaming sejak fase pertama tanpa memaksa transisi. |
| BUG-16 | `init_pilot()` / `load_clkt_manifest_indexes()` — 20 grup × batas 4 hanya mengizinkan 80 paparan tanpa reset, tidak cukup untuk 5M/10M token alignment. | Pilot memakai batas per epoch; produksi memeriksa batas atas berbasis byte. Verifikasi kapasitas token aktual per fase dan penolakan bila kurang; jangan wariskan pengulangan pilot ke produksi. |
| BUG-17 | `scripts/audit_crosslingual_leakage.py`, `scripts/train_pipeline.py` — path Windows absolut membuat audit basi di mesin lain. | Artefak lokal diregenerasi; preflight/dry-run lulus. Uji checkout baru, corpus berbeda, hash indeks berubah dan dependensi hilang. |
| BUG-18 | `scripts/run_clkt_pilot.py` — flag evaluasi hilang, suite 12 × 100M bisa berjalan tanpa batas gabungan atau berhenti saat gagal. | Generator lokal meneruskan probe, unseen dan output terisolasi, mendukung subset, batas default 1M token termasuk cadangan batch terakhir dan berhenti saat subprocess gagal. Uji penolakan sebelum launch serta kegagalan arm pertama; lihat BUG-29. |

## BUG-19–30 · Temuan terbuka dari inspeksi ulang

### [ ] BUG-19 · Kritis · P4 — paparan fakta tidak setara (terukur)

- **Lokasi:** `scripts/run_clkt_pilot.py:152–159`, `transformer/pretrain_dataset.cpp:459–489`.
- **Bukti:** D menerima 1.076 paparan lebih sedikit dari A (−5,24%) dan 1.074 lebih sedikit dari C. Tambahan alignment menggantikan fakta sumber. Menyalin file yang sama tidak menyamakan paparan. Kompensasi batas dokumen A dihitung sekali, padahal corpus berulang.
- **Lulus bila:** pisahkan anggaran fakta, general filler dan bridge. Kunci jadwal fakta per ID/bahasa/seed; tambahan alignment hanya menggantikan filler. Bandingkan jumlah aktual per fakta pada langkah optimizer yang berhasil, termasuk pengulangan, padding dan batch terakhir.

### [ ] BUG-20 · Kritis · P1/P5 — `passed` saat transfer nol (simulasi evaluator)

- **Lokasi:** `scripts/eval_crosslingual_transfer.py:476–506`, `transformer/train_cuda.cu::run_clkt_eval`.
- **Reproduksi:** jawab benar hanya satu fakta dev dalam bahasa sumber EN, semua jawaban lain salah tetapi tidak kosong. Hasil: 5/30 arah valid, 0/20 non-EN, akurasi sumber 16,67%, transfer dan combined transfer 0%, exit 0 `passed`. Tanpa denominator sama sekali evaluator sudah mengembalikan `inconclusive`.
- **Lulus bila:** bedakan evaluasi selesai secara teknis dari kelayakan promosi. Tetapkan ambang minimum fakta dikuasai per sumber, cakupan, akurasi sumber dan transfer dengan bahasa target benar. Cakupan kurang harus `inconclusive`; skor di bawah ambang tidak boleh mempromosikan fase. Laporkan hasil kontrol dan perbandingan pada fakta yang dikuasai kedua model.

### [ ] BUG-21 · Kritis · P1/P4 — hafalan ekstrem dan test tidak mencakup 30 arah (terukur)

- **Lokasi:** `scripts/run_clkt_pilot.py`, `transformer/pretrain_dataset.cpp:398–489`, `eval_data/clkt/`.
- **Bukti:** hanya 10 fakta, 20 grup bridge, tanpa general corpus independen. Rata-rata paparan per fakta dalam 110 batch: A 2.052, B 2.051, C 2.052, D 1.945. Proyeksi linear pada 100M token sekitar 430–460 ribu kali per fakta, bukan hasil training.
- **Cakupan:** dev satu fakta per bahasa; test hanya KO/AR/ID/ZH, sehingga maksimal 20/30 arah dan tidak dapat menguji EN→JA maupun JA→EN. Dua fakta unseen memberi 12 pertanyaan; satu hit saja = 8,33%, melampaui batas 5%.
- **Lulus bila:** gunakan fixture kecil hanya untuk smoke test. Tambahkan filler independen, batasi pengulangan, stratifikasi enam sumber di dev dan test, pisahkan grup sebelum rendering. Target awal 600 fakta terpapar dan 120 kontrol; laporkan denominator aktual dan interval ketidakpastian. Pertanyaan closed-book tidak boleh memuat bukti atau jawaban.

### [ ] BUG-22 · Kritis · P4 — kuota 5D belum ditegakkan secara global (inspeksi kode)

- **Lokasi:** `transformer/pretrain_dataset.cpp:365–395,1352–1386,1427–1456,1500–1534`.
- **Bukti:** file dipilih sebelum defisit record dievaluasi dalam shard. Kuota task yang tidak terwakili dapat hanya memicu peringatan. Bobot bahasa dan pencatatan cell tidak menjamin alokasi global. Sampler maju ketika batch dibaca meski optimizer bisa melewatkan update.
- **Lulus bila:** validasi kapasitas sebelum launch; pilih berdasarkan defisit lintas shard dan rekonsiliasi token non-PAD yang benar-benar dikomit lintas rank. Uji shard timpang, task kosong, langkah dilewati, resume dan transisi fase dengan panjang sama. Untuk kandidat 180B verifikasi general/knowledge/code/alignment 25/45/20/10%, serta parallel/wiki comparable/interleaved/anchor/QA/code-switch 6/4/3/2/2/1B. Gunakan target manifest masing-masing untuk kontrol dan 220B. Laporkan deviasi per fase, domain, bahasa, konteks, task dan arah.

### [ ] BUG-23 · Tinggi · P1 — nama saja lolos sebagai EN dan ID (direproduksi)

- **Lokasi:** `scripts/eval_crosslingual_transfer.py:94–138`.
- **Bukti:** `check_language_compliance("Nadia Darwish", lang)` menghasilkan `True` untuk `en` dan `id` ketika kedua hit kata penanda nol. Ini dapat menaikkan `combined_transfer` tanpa bukti bahasa jawaban.
- **Lulus bila:** nama, angka, dan teks tanpa bukti bahasa memadai berstatus tidak dapat dinilai; nilai fakta tetap terpisah. Uji kalimat EN/ID yang benar, tertukar, dan jawaban ambigu di enam bahasa.

### [ ] BUG-24 · Tinggi · P1/P5 — jawaban kosong tersimpan sebagai sukses (direproduksi)

- **Lokasi:** `scripts/eval_crosslingual_transfer.py:238–255`.
- **Bukti:** hasilkan 36 jawaban kosong dengan status `ok`, lalu ulangi dengan fungsi inferensi yang valid dan cache sama. Seluruh 36 tetap kosong; kedua evaluasi `incomplete`.
- **Lulus bila:** resume hanya memakai hasil valid dan tidak kosong; ulangi baris kosong, whitespace, error atau timeout. Uji cache campuran dan pastikan baris valid tidak diinferensi ulang.

### [ ] BUG-25 · Tinggi · P1 — audit hanya memeriksa keberadaan fakta (direproduksi)

- **Lokasi:** `scripts/audit_crosslingual_leakage.py:472–504`.
- **Bukti:** ubah satu `exposure_count` menjadi 999 pada salinan manifest, corpus berisi satu kemunculan. Audit baru dan freshness tetap lolos.
- **Lulus bila:** cocokkan jumlah materialisasi per ID dan bahasa dengan kontrak, tolak kekurangan dan kelebihan, laporkan selisih. Catat paparan optimizer terpisah dari jumlah salinan di disk (BUG-19).

### [ ] BUG-26 · Tinggi · P5 — resume dapat melewati gate yang belum dibuat (risiko kode)

- **Lokasi:** `transformer/train_cuda.cu:1919–1936,2035–2060,2430–2478`.
- **Skenario:** proses berhenti sesudah checkpoint fase disimpan, sebelum atau selama NTP, sebelum marker CLKT dibuat. Resume menghitung fase dari token lalu hanya memeriksa marker yang ada.
- **Lulus bila:** simpan kewajiban evaluasi bersama generasi checkpoint. Gate hilang, rusak, salah generasi atau belum lulus harus memblokir promosi sampai dievaluasi ulang. Simulasikan interupsi di setiap batas simpan, NTP dan CLKT, termasuk dua fase dengan panjang sama.

### [ ] BUG-27 · Tinggi · P4 — risiko deadlock checkpoint DDP (belum diuji GPU)

- **Lokasi:** `transformer/train_cuda.cu:2340–2410,3259–3265`.
- **Skenario:** waktu lokal rank 0 melewati `TW_UPLOAD_INTERVAL_SEC` lebih dahulu. Rank 0 masuk collective `save_generation`, rank lain melanjutkan training. Sinyal berhenti yang diterima satu rank juga bisa membedakan urutan collective.
- **Lulus bila:** semua rank menyepakati keputusan simpan/berhenti sebelum bercabang. Uji dua GPU dengan jeda antar-rank, sinyal satu rank dan kegagalan tulis; semua selesai atau gagal bersama tanpa hang dan tanpa marker parsial.

### [ ] BUG-28 · Menengah · P0/P4 — auto-resume mengubah fingerprint (dry-run)

- **Lokasi:** `scripts/train_pipeline.py::build_pretrain_cmd`, `write_pipeline_run_json`, `stage_already_done`.
- **Bukti:** simpan fingerprint dry-run pertama, buat placeholder `train_state.txt` dan checkpoint final di direktori sementara. Perintah identik berikutnya menambah `--resume` ke `effective_cli`; fingerprint berubah dan `[SKIP]` tidak muncul.
- **Lulus bila:** pisahkan identitas eksperimen dari flag operasional. Run selesai dengan gate valid dilewati; perubahan seed, data, model atau konfigurasi eksperimen tetap terdeteksi.

### [ ] BUG-29 · Menengah · P0/P5 — seed dan evaluasi pilot tidak diwajibkan launcher (dry-run)

- **Lokasi:** `scripts/train_pipeline.py:521–578`, `scripts/run_clkt_pilot.py`.
- **Bukti:** manifest B seed 42 diterima dengan `--seed 99`. Percobaan terpisah dengan `--clkt_eval_probes` dan `--clkt_eval_unseen` kosong juga exit 0. Generator normal meneruskan flag, tetapi launcher tidak menegakkan kontraknya.
- **Lulus bila:** tolak seed berbeda dan evaluasi wajib yang hilang sebelum training pilot. Verifikasi hash input, split dev, kontrol unseen serta lokasi output unik. Pisahkan mode diagnostik tanpa evaluasi dari run yang boleh dipromosikan.

### [ ] BUG-30 · Menengah · P5 — jawaban kosong dihitung sebagai kasus long-context valid (inspeksi kode)

- **Lokasi:** `scripts/eval_ntp_phase.py:334–444`.
- **Bukti:** `counts_full_length` hanya memeriksa mode original, status dan truncation. String kosong dapat dihitung sebagai kasus valid dan menghasilkan exit 0.
- **Lulus bila:** keluaran kosong atau whitespace berstatus `incomplete`, tidak masuk penyebut valid dan menyebabkan exit nonzero. Uji original pada 10/50/90% serta kontrol removed/swapped. Pisahkan diagnostik dengan bukti dari transfer closed-book.

## Prioritas setelah inspeksi ulang

1. **Sebelum perbandingan berbayar:** BUG-19/21, BUG-20/23, BUG-24/25, lalu BUG-28/29. Ulangi pengukuran paparan dan simulasi negatif sebelum memakai GPU.
2. **Sebelum multi-phase atau DDP:** BUG-26/27 serta build dan smoke test CUDA. Replay sampler CPU tidak membuktikan resume model dan optimizer.
3. **Sebelum scaling:** BUG-22 untuk produksi dan BUG-30 untuk long-context. Jangan gunakan PASS teknis atau hasil fixture kecil sebagai bukti efektivitas alignment.

---

## Riwayat audit BUG-01–13

**Status awal pada [e4041da](https://github.com/DaffaNaufalRachmat123/transformer_1b_cuda/tree/e4041da): 9 kritis, 4 prioritas tinggi.** Pada revisi tersebut build inferensi gagal, eksperimen belum menjamin batch berbeda, dan evaluasi bisa melaporkan sukses tanpa prediksi valid.

Rujukan: [5D Plan](5D_PLAN.md) · [Audit awal](CROSS_LINGUAL.md) · [Eksekusi P0–P5](CROSS_LINGUAL_EXECUTION_PLAN.md). Nomor baris mengacu pada revisi audit. Urutan di bawah mengikuti dependensi perbaikan; ID mempertahankan nomor audit. Centang setelah uji penerimaan lulus dan simpan bukti beserta commit perbaikannya.

## Bukti awal

- Lulus lokal: 27 tes Python, 3 tes packer C++, kompilasi `dataset_check`, kesetaraan ID tokenizer Python/C++ pada fixture, preflight sampel dan dry-run launcher 180B.
- Gagal lokal: syntax `tools/infer.cpp`, pemeriksaan C++ terisolasi helper trainer, penolakan corpus kosong dan propagasi kegagalan inferensi.
- Belum diuji: build CUDA penuh, training GPU, DDP, resume lintas proses dan skor transfer checkpoint nyata. Temuan integrasi di bawah berasal dari inspeksi kode dan artefak, bukan hasil training.

## 1. Pulihkan build

### [ ] BUG-06 · Kritis · P3 — deklarasi helper trainer *(kode diperbaiki; menunggu build NVCC di server Linux/CUDA)*

- **Lokasi:** [`transformer/train_cuda.cu:131–194`](transformer/train_cuda.cu#L131-L194), deklarasi di L266, L271, L279.
- **Masalah:** `budget_progress()` dan `run_clkt_eval()` memakai `g_tokens_processed`, `g_eval_infer_bin` dan `shell_quote()` sebelum dideklarasikan. Pemeriksaan helper secara terisolasi menghasilkan tiga `undeclared identifier`.
- **Perbaikan:** tempatkan definisi helper sesudah dependensinya atau sediakan deklarasi yang benar tanpa menduplikasi state global.
- **Lulus bila:** target `train_pretrain_cuda` berhasil dibangun dengan NVCC; smoke test mode lama dan CLKT mencapai satu optimizer step. Verifikasi build `USE_DDP` secara terpisah.

### [ ] BUG-11 · Kritis · P5 — binary inferensi gagal dibangun *(kode diperbaiki; menunggu build `c++` di server Linux/CUDA)*

- **Lokasi:** [`tools/infer.cpp:208–252`](tools/infer.cpp#L208-L252), pemanggilan di L614.
- **Masalah:** `check_strict_context()` didefinisikan di dalam `stream_generate()`, `g_strict_context` berada di scope yang salah, dan deklarasi lokal `max_ctx` terhapus.
- **Perbaikan:** pindahkan flag dan helper ke scope file. Pulihkan `const int max_ctx = (int)model.max_ctx();` di `stream_generate()`.
- **Lulus bila:** `c++ -std=c++17 -I. -fsyntax-only tools/infer.cpp` dan build binary berhasil. `--prompt_file` menerima multiline; `--strict_context` menolak kelebihan satu token sebelum memotong prompt.

## 2. Cegah hasil audit dan evaluasi palsu

### [x] BUG-01 · Kritis · P1 — corpus kosong bisa lulus audit *(lulus uji lokal: `test_bug01_empty_corpus_diagnostic_and_stale_audit_blocked` + strict `preflight_pretrain`/`train_pipeline`)*

- **Lokasi:** [`scripts/audit_crosslingual_leakage.py:432–453`](scripts/audit_crosslingual_leakage.py#L432-L453), [`scripts/preflight_pretrain.py:287–303`](scripts/preflight_pretrain.py#L287-L303), [`scripts/train_pipeline.py:531–566`](scripts/train_pipeline.py#L531-L566).
- **Bukti:** direktori kosong tanpa `--exposures` menghasilkan `PASS scanned=0 leaks=0 quarantined=0 missing_exposures=0`, exit 0. Wrapper hanya memeriksa laporan bila path diberikan.
- **Perbaikan:** di mode CLKT ketat, wajibkan corpus terbaca dan tidak kosong, daftar paparan serta laporan yang cocok dengan hash corpus dan probe. Bandingkan cakupan dengan seluruh fakta yang seharusnya terpapar, bukan hanya ID dalam manifest. Audit diagnostik tanpa paparan tidak boleh dipakai sebagai izin training.
- **Lulus bila:** corpus kosong, manifest kosong/hilang, satu fakta hilang, laporan kedaluwarsa, kebocoran atau karantina terbuka menghentikan peluncuran. Fixture bersih dengan semua paparan benar tetap lulus.

### [x] BUG-02 · Kritis · P1/P5 — seluruh inferensi gagal tetapi exit 0 *(lulus uji lokal Python: `test_bug02_missing_binary_and_zero_denom_gate_status`; propagasi `train_cuda.cu` menunggu build NVCC)*

- **Lokasi:** [`scripts/eval_ntp_phase.py:160–174`](scripts/eval_ntp_phase.py#L160-L174), [`scripts/eval_crosslingual_transfer.py:519–592`](scripts/eval_crosslingual_transfer.py#L519-L592), [`transformer/train_cuda.cu:165–191`](transformer/train_cuda.cu#L165-L191) dan L3166–3168.
- **Bukti:** evaluator langsung dengan binary hilang menghasilkan 36 status `error`, `valid=0/30`, `macro30=None`, exit 0. Trainer memeriksa keberadaan binary, tetapi masih menganggap exit 0 sebagai `passed`. Hasil gate final diabaikan.
- **Perbaikan:** periksa return code subprocess meskipun `strict_context` mati. Pisahkan kegagalan teknis, data tidak cukup dan jawaban salah. Tulis laporan kegagalan, kembalikan status nonzero bila evaluasi wajib tidak lengkap, teruskan ke seluruh rank dan wrapper termasuk tahap final. Jangan menyamakan skor nol yang sah dengan error proses.
- **Lulus bila:** binary hilang, binary ada tetapi exit nonzero, timeout, dan prediksi kosong tidak dapat memberi `passed`. Hasil tanpa penyebut valid diberi `INCONCLUSIVE`. Pastikan evaluasi lengkap dengan jawaban salah tetap tercatat sebagai pengukuran.

### [x] BUG-03 · Kritis · P1 — cache lintas checkpoint *(lulus uji lokal: `test_bug03_cross_checkpoint_cache_invalidation_even_same_path`)*

- **Lokasi:** [`scripts/eval_crosslingual_transfer.py:178–196`](scripts/eval_crosslingual_transfer.py#L178-L196).
- **Masalah:** kunci resume hanya `(fact_id, tgt_lang)`. Direktori output yang digunakan ulang dapat melaporkan jawaban checkpoint sebelumnya.
- **Perbaikan:** tambahkan fingerprint isi checkpoint, probe, tokenizer, konfigurasi model, prompt dan decoding. Tolak cache lama tanpa identitas lengkap. Terapkan juga pada kontrol negatif.
- **Lulus bila:** checkpoint A lalu B pada direktori sama menjalankan ulang semua query B, termasuk saat file model ditimpa di path sama. Resume B identik hanya mengulang query gagal atau belum selesai.

### [x] BUG-13 · Tinggi · P5 — keputusan GO tanpa bukti audit *(lulus uji lokal: `test_bug13_missing_audit_or_unseen_or_control_proof_never_issues_go`)*

- **Lokasi:** [`scripts/report_clkt.py:154–200`](scripts/report_clkt.py#L154-L200).
- **Masalah:** `leakage_audit_passed` yang tidak tersedia dianggap `True`. Keputusan mempertahankan kontrol juga perlu bukti kelayakan kontrol itu sendiri.
- **Perbaikan:** wajibkan bukti audit kedua run, kontrol negatif, kecocokan versi probe dan jumlah fakta yang dikuasai per bahasa. Bedakan bukti tidak tersedia dari audit gagal.
- **Lulus bila:** bukti hilang → `INCONCLUSIVE`; kebocoran terkonfirmasi → `HOLD`; `GO` hanya untuk run terpilih yang memenuhi semua syarat.

## 3. Hubungkan dataset, sampler dan eksperimen

### [ ] BUG-04 · Kritis · P2/P3 — manifest tidak membawa pasangan berindeks *(Python lulus uji lokal + `paired_required` & `indexed_shards` terisi; C++ menunggu `./build/test_clkt_packer`)*

- **Lokasi:** [`scripts/build_128k_longctx_corpus.py:315–320`](scripts/build_128k_longctx_corpus.py#L315-L320) dan L476, [`scripts/compile_clkt_plan.py:174`](scripts/compile_clkt_plan.py#L174), [`transformer/pretrain_dataset.cpp:103–121`](transformer/pretrain_dataset.cpp#L103-L121).
- **Bukti:** kedua manifest produksi dan 12 manifest pilot yang disimpan memiliki `indexed_shards: []`. Data `mixed` biasa tidak otomatis masuk ke packer pasangan.
- **Perbaikan:** teruskan indeks hasil builder ke compiler dan loader. Verifikasi path, arah, batas target dan jumlah record sebelum prefetch. Tolak manifest tanpa pasangan saat treatment mewajibkannya. Kontrol unpaired harus dinyatakan eksplisit.
- **Lulus bila:** fixture berindeks mencapai `next_batch()` dengan `record_id` sesuai, `pairs_committed > 0` setelah update pada arm paired dan nol pada kontrol. Hilangkan indeks untuk memastikan run paired ditolak.

### [ ] BUG-05 · Tinggi · P3 — checksum belum diverifikasi oleh C++ *(FIPS 180-4 SHA-256 ditambahkan di `pretrain_dataset.cpp` & `test_clkt_packer.cpp`; menunggu build C++ di Linux)*

- **Lokasi:** [`transformer/pretrain_dataset.cpp:142–165`](transformer/pretrain_dataset.cpp#L142-L165) dan L973–985; referensi [`llm_data_pipeline/mixing/crosslingual.py:318–334`](llm_data_pipeline/mixing/crosslingual.py#L318-L334).
- **Masalah:** loader membaca checksum dan memeriksa rentang byte, tetapi belum mencocokkan isi aktual sebelum tokenisasi.
- **Perbaikan:** verifikasi byte final sesuai kontrak writer Python, atau validasi shard dan indeks yang terikat pada manifest sebelum konsumsi. Laporkan file dan ID yang gagal.
- **Lulus bila:** perubahan satu byte dengan ukuran file sama ditolak sebelum batch keluar. Fixture UTF-8 valid tetap lolos di Python dan C++.

### [x] BUG-07 · Kritis · P4 — treatment A/B/C/D belum dibuktikan berbeda *(lulus uji lokal: `test_pilot_suite_a_to_d_distinct_treatments_fingerprints_and_portable_paths`; B=5 arah vs C=30 arah, fingerprint berbeda)*

- **Lokasi:** [`scripts/run_clkt_pilot.py:61–140`](scripts/run_clkt_pilot.py#L61-L140), [`scripts/compile_clkt_plan.py:174–177`](scripts/compile_clkt_plan.py#L174-L177).
- **Bukti:** B dan C seed 42 memiliki `plan_fingerprint` sama (`ac2de3d8421d254ce8dead37`). `pilot_run` ditambahkan setelah fingerprint dihitung. Semua memakai data directory yang sama tanpa jalur runtime yang menerapkan `paired` dan `rotate_directions`. Script menghasilkan daftar perintah, bukan bukti run telah dieksekusi.
- **Perbaikan:** materialisasikan tiap treatment atau terapkan saat sampling. Hitung fingerprint setelah metadata dan indeks final. Gunakan jumlah marker aktual untuk kompensasi kontrol. Pisahkan mode generate dan execute dengan jelas.
- **Lulus bila:** trace batch menunjukkan A dokumen terpisah, B pasangan urutan tetap 5%, C pasangan dengan rotasi arah 5%, D rotasi 10%. B dan C memiliki fingerprint berbeda. Pastikan fakta sumber dan jumlah token isi sebanding.

### [ ] BUG-08 · Kritis · P4 — kuota 5D belum diterapkan penuh di runtime *(seleksi sel berbasis sisa kuota, `max_group_repeats`, isolasi `mixed` non-indeks & rekonsiliasi non-PAD ditambahkan di C++/CUDA; menunggu verifikasi runtime C++/GPU)*

- **Lokasi:** [`transformer/pretrain_dataset.h:376–379`](transformer/pretrain_dataset.h#L376-L379), [`transformer/pretrain_dataset.cpp:885–888`](transformer/pretrain_dataset.cpp#L885-L888), [`transformer/train_cuda.cu:2234–2236`](transformer/train_cuda.cu#L2234-L2236).
- **Masalah:** setter bobot alignment tersedia tetapi tidak ditemukan pemanggilan dari trainer. Bobot file dan jumlah pasangan global tidak membuktikan pencapaian kuota per fase, domain, tugas dan arah.
- **Perbaikan:** muat target tiap fase, pilih sel berdasarkan sisa kuota token non-PAD, batasi paparan per grup, rekonsiliasi token aktual setelah update. Catat sel kosong dan realokasi. Jangan menghitung seluruh `mixed` sebagai alignment.
- **Lulus bila:** simulasi dengan data cukup mencapai 5% dan 10% sesuai arm dengan toleransi yang ditetapkan sebelum run. Total per sel cocok dengan counter global; pergantian fase tidak memakai shard lama. Uji juga saat suatu arah kosong.

### [ ] BUG-09 · Kritis · P4 — seed pilot belum mengendalikan trainer *(forwarding `--seed` Python lulus uji lokal; `init_params(weight_seed)` & stream RNG terpisah di `train_cuda.cu` menunggu build NVCC)*

- **Lokasi:** [`scripts/train_pipeline.py:108–168`](scripts/train_pipeline.py#L108-L168) dan L445, [`transformer/train_cuda.cu:1887–1894`](transformer/train_cuda.cu#L1887-L1894).
- **Masalah:** Python menerima `--seed`, tetapi seed dasar dataset C++ masih `42ULL`. Label 42/43/44 bukan bukti tiga replikasi berbeda.
- **Perbaikan:** teruskan seed ke CLI trainer, inisialisasi model, sampling, shuffle dan pemilihan arah. Pisahkan stream RNG untuk bobot, urutan data, treatment dan rank. Simpan seed efektif di log dan checkpoint.
- **Lulus bila:** seed sama mereproduksi urutan ID pada konfigurasi sama, seed berbeda mengubah urutan. A–D dengan seed sama harus memulai dari bobot identik.

### [ ] BUG-10 · Tinggi · P4 — resume sampler belum konsisten dengan checkpoint *(generasi atomik, `manifest_sha256`, `step` & `world_size` + `clkt_cell_quotas_` ditambahkan di C++/CUDA; menunggu build & uji resume lintas proses)*

- **Lokasi:** [`transformer/pretrain_dataset.cpp:229–306`](transformer/pretrain_dataset.cpp#L229-L306), [`transformer/train_cuda.cu:1902–1918`](transformer/train_cuda.cu#L1902-L1918) dan L3070–3099.
- **Masalah:** snapshot RNG dan counter belum menyimpan posisi shard aktif, antrean prefetch atau resep replay lengkap. Verifikasi mengandalkan path manifest. Marker sampler dapat terbit sebelum checkpoint model selesai.
- **Perbaikan:** simpan satu generasi untuk model, optimizer, sampler tiap rank, fingerprint manifest, kuota dan record tertunda. Publikasikan marker terakhir setelah semua komponen berhasil. Saat resume cocokkan step, world size dan hash. Gunakan generasi lengkap terakhir jika proses terputus.
- **Lulus bila:** run kontinu dan resume menghasilkan 100 record ID berikutnya serta counter identik. Simulasikan kegagalan saat save dan pergantian fase; jangan campur step model dan sampler.

## 4. Lengkapi validasi konteks panjang

### [x] BUG-12 · Tinggi · P5 — helper pengujian bukti belum dipanggil evaluator produksi *(lulus uji lokal: `test_bug12_production_clkt_evidence_mode_reports_positions_and_excludes_truncated`)*

- **Lokasi:** [`scripts/eval_ntp_phase.py:60–120`](scripts/eval_ntp_phase.py#L60-L120) dan L312–319.
- **Masalah:** `build_clkt_evidence_prompt()` sudah diuji, tetapi `main()` masih menggunakan jalur NTP lama. Skor NTP tidak membuktikan transfer closed-book atau retrieval pada 128K token aktual.
- **Perbaikan:** sediakan mode QA bukti lintas bahasa yang memanggil helper untuk posisi 10/50/90%, bukti dihapus dan ditukar. Gunakan `--prompt_file`, `--strict_context`, dan panjang token setelah framing. Pisahkan laporan dari NTP dan closed-book.
- **Lulus bila:** hasil setiap fase mencantumkan panjang aktual, posisi bukti, ruang generasi, arah bahasa dan status truncation. Input yang terpotong tidak dihitung sebagai pengujian panjang penuh.

## Kekurangan data dan konfigurasi sebelum benchmark

- [ ] **Cakupan:** inventory sampel mencatat 4/30 arah. Siapkan fixture 30 arah termasuk 20 non-EN lalu ukur ulang pada batch aktual. Hasil sampel bukan estimasi cakupan produksi.
- [ ] **Ukuran benchmark:** 12 fakta manual = 6 dev + 4 test + 2 unseen. Test belum punya sumber EN/JA. Tambah fakta unik terkontrol per bahasa; pisahkan dev/test sebelum rendering. Target awal 600 fakta terpapar dan 120 kontrol untuk pilot. Syarat keputusan skala adalah fakta *dikuasai*, bukan sekadar tersedia; tambah data jika penyebut kurang.
- [ ] **Jadwal:** `pretrain220b_128k` memakai 140/26/16/14/12/12B. Kandidat 5D melalui `pretrain_clkt` memakai 143/33/17,6/13,2/8,8/4,4B. Catat launcher dan jadwal efektif di setiap hasil; jangan bandingkan treatment sambil mengubah curriculum.
- [ ] **Portabilitas:** regenerasi perintah pilot untuk host aktual. Sejumlah artefak berisi path Windows. `scripts/build_corpus_balance_25b.py:38–42,591–606` bergantung pada engine lokal dan DLL. Pisahkan decoding shard lama 65K dari penghitungan paparan final dengan `vocab_10` 98.304. Jangan menyimpulkan 216 sel terpenuhi hanya dari estimasi byte.

## Urutan verifikasi ulang

1. Perbaiki BUG-06 dan BUG-11. Jalankan pemeriksaan syntax, build, tes Python dan C++.
2. Tutup BUG-01/02/03/13. Simulasikan corpus kosong, proses inferensi gagal dan checkpoint diganti pada output lama.
3. Tutup BUG-04/05/07/08/09. Periksa trace A–D dari builder sampai batch pada CPU sebelum membayar GPU.
4. Tutup BUG-10 dan BUG-12. Verifikasi resume serta pengukuran panjang konteks secara terpisah.
5. Jalankan smoke test GPU beranggaran terbatas setelah pemeriksaan lokal lulus. Simpan log build, paparan dan skor. Jangan mengambil keputusan skala dari fixture kecil.

Perintah regresi dasar dari root repo (target CMake memerlukan direktori build terkonfigurasi):

```bash
python3 -B -m unittest discover -s scripts -p 'test_clkt*.py'
python3 -B -m unittest discover -s scripts -p 'test_crosslingual_transfer.py'
c++ -std=c++17 -I. -fsyntax-only tools/infer.cpp
cmake --build build --target dataset_check test_clkt_packer train_pretrain_cuda
./build/test_clkt_packer
```
