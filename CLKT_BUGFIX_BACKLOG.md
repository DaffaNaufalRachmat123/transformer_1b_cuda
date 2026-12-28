# CLKT — bug dan kekurangan yang masih terbuka

**Status pada [e4041da](https://github.com/DaffaNaufalRachmat123/transformer_1b_cuda/tree/e4041da): 9 kritis, 4 prioritas tinggi. Tunda benchmark A/B berbayar.** Build inferensi gagal, eksperimen belum menjamin batch yang berbeda, dan evaluasi bisa melaporkan sukses tanpa prediksi valid.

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
