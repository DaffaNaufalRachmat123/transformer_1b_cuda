# Rencana Benchmark CLKT v3 (Revisi Total dari 0) — 13 Domain Disk `D:` & Tangga Skala `SMALL → MAX (1.37B)`

> [!IMPORTANT]
> Dokumen ini dianalisis ulang **dari nol** berdasarkan seluruh fakta kode & spesifikasi proyek ([5D_PLAN.md](../5D_PLAN.md), [HACKING_PLAN.md](../HACKING_PLAN.md), [CROSSIC_PT_4D_PLAN.md](../CROSSIC_PT_4D_PLAN.md), [PLAN_03_CLKT.md](../PLAN_03_CLKT.md), dan [CLKT_ANALYSIS.md](../CLKT_ANALYSIS.md)).
> Tiga perubahan fundamental dibanding draf sebelumnya:
> 1. **100% Data Lokal dari Disk `D:`** (dibangun di PC Desktop Windows yang memiliki `D:\transformer_175b_data` & `D:\korpus_bahasa`, lalu diunggah sebagai bundle bersih teraudit ke GPU Vast.ai).
> 2. **Seluruh 13 Domain Resmi `260b_128k` Wajib Hadir** — bukan cuma di data latihnya, tapi juga di **fakta uji CLKT** dan **uji retensi per-domain**, serta mengikuti **paritas fertilitas 6 bahasa `vocab_10`**.
> 3. **Tangga 4 Level (`SMALL → MEDIUM → LARGE → MAX 1.37B`)** yang memetakan secara jujur dan objektif kemampuan CLKT apa yang **benar-benar bisa muncul** di tiap skala, batasannya apa, dan berapa biaya riilnya (berdasarkan throughput GPU hasil benchmark kita hari ini).

---

## 1. Bedah Jujur dari Nol: Kenapa Tes CLKT #1 & #2 Sebelumnya "Lumayan tapi Masih Kurang"?

Jika dibandingkan dengan target produksi kita (`1.37B`, 6 bahasa, **13 domain**, `4K–128K`), dua tes CLKT sebelumnya punya **7 kelemahan struktural** yang bisa kita lihat langsung di kode:

1. **Data latih dulu HANYA 1 domain (prosa umum), bukan 13 domain:**
   - Di [build_clkt_v2_from_local_d.py](../scripts/build_clkt_v2_from_local_d.py) (`extract_local_prose`), builder dulu cuma mengambil `*_clean_pilot.txt` / `*_prose_*` (`12 MB/bahasa`). **0% `code_docs`, 0% `math_reasoning`, 0% `cybersec_standards`, 0% `medicine_applied`, 0% `social_law_finance`, 0% `unknown_other`!**
   - Akibatnya, tes dulu tidak mewakili kondisi full training `1.37B` — kita tidak tahu apakah metode alignment merusak *Code/Math/Cybersec*, dan tidak tahu apakah fakta klinis/siber/hukum ikut tertransfer.
2. **Alokasi bahasa dulu rata `12 MB/bahasa` (mengabaikan fertilitas `vocab_10`):**
   - Di `vocab_10`, bahasa Arab (`AR`) butuh **`1.737×` lebih banyak token** daripada Inggris (`EN`) untuk informasi yang sama (`KO 1.327×`, `JA 1.267×`, `ZH 1.176×`, `ID 1.015×`, `EN 1.000×`). Memberi `12 MB` rata berarti `AR` dan `KO` menerima **30–40% lebih sedikit informasi semantik** daripada `EN` — makanya arah `AR/KO` dulu lemah!
3. **"Amnesia Alias Track 2" di Stage 3 (Bug desain nyata di v2):**
   - `entity_aliases_only.txt` hanya dimasukkan di Warm-Start (`TW_W_MIXED=0.025`), lalu **dihapus total saat masuk Stage 3** (`90M` token = 1.373 step update!). Model kecil lupa pasangan nama lintas aksara (`Kevorata-301 ↔ ケヴオラタ301`) tepat ketika belajar fakta baru!
4. **Otak model terlalu kecil vs tabel kamus `98,304`:**
   - Tes #1 (`116M`): `54.2%` parameter habis di embedding → **otak Transformer cuma `53.1M`**.
   - Tes #2 (`160.8M`): `46.9%` parameter habis di embedding → **otak Transformer cuma `85.3M`**.
5. **Overfit jembatan + bug kuota lama:**
   - Di Tes #2, jembatan cuma **135 pasang/arah** diulang **~45×**, fakta cuma angka (geografi), `fact_max_repeats=0` (tidak terkunci), dan sebelum 6 perbaikan GPU kita hari ini, `pretrain_dataset.cpp` mengalami under-delivery `facts` `-25.7%` serta kebocoran phantom `delivered_tokens` tiap save checkpoint!
6. **Warm-Start di-fork setelah LR decay habis (bobot sudah "kaku"):**
   - Di Tes #1 & #2, Warm-Start berjalan sampai LR hampir 0, baru di-fork ke Arm A & C — padahal fork dari fase *stable plateau* (sebelum decay) membuat bobot jauh lebih lentur menyerap alignment.
7. **Eval CPU lambat (30–50 menit) & belum ada *Positive Control*:**
   - Separuh budget GPU dulu terbuang untuk menunggu `infer` CPU. Sekarang [infer_gpu.py](../scripts/infer_gpu.py) sudah lulus `V09` (**15–20× lebih cepat di GPU**), sehingga 90%+ budget dipakai melatih model!

---

## 2. Integrasi 13 Domain Disk `D:` + Paritas Fertilitas 6 Bahasa

Semua 13 domain dari [5D_PLAN.md](../5D_PLAN.md) (`260b_128k` Stage 0) **wajib masuk** sejak Warm-Start hingga Stage Fork, dengan pembagian proporsi & sumber Disk `D:` berikut:

| # | Kode Domain (`5D_PLAN`) | Porsi di Benchmark (Ikut S0 `260B`) | Sumber Aktual di Disk `D:` (PC Desktop) | Peran Khusus di Benchmark CLKT v3 |
|---:|---|---:|---|---|
| 1 | `edu_textbooks` | **15.4%** | `corpus_clean_pilot_98k`, `corpus_6tier_balanced_98k`, `corpus_128k_natural/*/wikibooks*`, `corpus_opsi1_103b/04c,04e,04g,04i` | Fondasi penjelasan terstruktur 6 bahasa + fakta konsep akademik |
| 2 | `web_news` | **19.5%** | `corpus_clean_pilot_98k`, `corpus_6tier_balanced_98k`, `corpus_opsi1_103b/04a,04b,04d,04f,04h,04j` | Fondasi tata bahasa alami 6 bahasa + cek retensi bahasa umum |
| 3 | `code_docs` | **11.3%** | `corpus_6tier_balanced_98k/code`, `fresh_2026_corpus/mdn_docs`, `progit`, `corpus_128k_natural/code/repos_topo*`, `04m_code_6lang_hq` | **CrossIC-PT Docs (MDN/ProGit)** + fakta API/flag fiktif + **gate anti-regresi Code** |
| 4 | `math_reasoning` | **7.5%** | `corpus_6tier_balanced_98k/math`, `fresh_2026_corpus/math_6lang`, `04l_math_6lang_hq` | Fakta teorema/konstanta fiktif + **gate anti-regresi Math** |
| 5 | `natural_sciences` | **5.4%** | `fresh_2026_corpus/science_6lang`, `corpus_128k_natural/*/openstax*`, `04n_books_stem_6lang_hq` | **CrossIC-PT Wiki QID STEM** + fakta sains/fisika/kimia fiktif |
| 6 | `books_literature` | **6.0%** | `corpus_128k_natural` (`wikisource`, `doab`), `04g_ja_edu_books` (Aozora), `04n_books_stem_6lang_hq` | Dokumen panjang utuh `8K–32K+` + fakta karya/penulis/warna simbol (**Track 3**) |
| 7 | `social_law_finance` | **4.8%** | `fresh_2026_corpus/social_law_finance`, `04n_books_stem_6lang_hq` (CaseLaw/Regulations/Wiki 5L) | Fakta pasal/regulasi/tarif fiktif lintas 6 bahasa |
| 8 | `medicine_applied` | **4.9%** | `fresh_2026_corpus/medrag`, `04n_books_stem_6lang_hq` (PubMed/Wiki Med 5L) | **Flagship transfer klinis:** fakta patogen/obat/dosis fiktif (0 halusinasi angka) |
| 9 | `qa_forum_dialog` | **4.3%** | `corpus_clean_pilot_98k`, `corpus_6tier_balanced_98k` (StackExchange/QA), `04k` | Melatih pola tanya-jawab alami 6 bahasa (menaikkan Greedy EM tanpa SFT!) |
| 10 | `humanities_culture` | **3.9%** | `corpus_clean_pilot_98k`, `corpus_6tier_balanced_98k`, Wiki QID sejarah/budaya | Fakta sejarah/budaya & nilai konsep yang harus diterjemahkan (**Track 3**) |
| 11 | `cybersec_standards` | **5.3%** | `fresh_2026_corpus/cybersec_defensive_2026` (OWASP/ASVS/Wiki QID Cybersec 6-lang), `cybersec_ctf_6lang`, `04k_cybersec_6lang_hq` | **Flagship transfer siber:** fakta CVE-2099/protokol/port fiktif + **CrossIC-PT OWASP** + **gate anti-regresi Cybersec** |
| 12 | `parallel_bridges` | **Variabel CLKT (`4.8%` vs `10%`)** | `fresh_2026_corpus/bridges/mixed` (Wiki QID 6-lang + parallel), `corpus_6tier_balanced_98k/mixed`, `corpus_175b/02e_multilingual_parallel` (WikiMatrix/TED/OPUS Non-EN) | **Inti eksperimen:** `A0` terpisah vs `B1` Pure CrossIC-PT vs `C2` Hybrid |
| 13 | `unknown_other` | **5.5%** *(sisa disesuaikan saat alignment 10%)* | `D:\korpus_bahasa\data\korpus\*.jsonl` (V4-sanitized, **strict cap `≤ 3.5×` epoch**) + long-tail bersih 6 bahasa | Memastikan perilaku Domain #13 teruji sejak benchmark + **cek anti-overfit cap `≤ 3.5×`** |

> [!CAUTION]
> **Dua Guard Wajib Saat Tarik Data dari Disk `D:`:**
> 1. **Skip Direktori Corrupt:** Builder wajib melewati semua path mengandung `*corrupt_skip*` (khususnya `D:\transformer_175b_data\corpus_balance_25b\03g_exfat_corrupt_skip\03g_0000.tok.zst`).
> 2. **Status Domain #13 (`HACKING_PLAN.md`):** Untuk *full training `260B`*, Domain #13 penuh (`14.20B`) masih menunggu pasokan `≥ 18.46B`. **Tetapi untuk benchmark CLKT (`0.6B–5B` token)**, porsi `5.5%` hanya membutuhkan **`33M–275M` token** — sehingga `D:\korpus_bahasa\data\korpus` + long-tail bersih di Disk `D:` sudah mencukupi **tanpa melanggar batas `≤ 3.5×` epoch**!
> 3. **Paritas Fertilitas 6 Bahasa (`5D_PLAN.md` §2.2):** Semua 13 domain ditarik dengan rasio token aktual **`EN 23.4% / AR 20.6% / KO 15.7% / JA 15.0% / ZH 13.9% / ID 11.4%`** (bukan rata MB), sehingga `AR`, `KO`, `JA` tidak lagi kekurangan konten semantik.

---

## 3. Tangga Skala Objektif: `SMALL` → `MEDIUM` → `LARGE` → `MAX (1.37B)`

Karena model kecil (`280M`) memang punya batasan alami yang tidak bisa "dipaksa" oleh trik data semata, berikut peta **4 level benchmark dari Small sampai Max** — dihitung presisi menggunakan parameter aktual `vocab_10=98,304` dan throughput riil yang baru saja kita ukur di GPU Vast.ai (`RTX 5090` FP8):

| Dimensi | **Level 1: SMALL** *(Screening Cepat)* | **Level 2: MEDIUM** *(Sweet Spot Ilmiah)* | **Level 3: LARGE** *(Ambang Emergence)* | **Level 4: MAX** *(Produksi `1.37B` Asli!)* |
| :--- | :--- | :--- | :--- | :--- |
| **Arsitektur (`d / L / hq:hkv / ffn`)** | `1024 / 16 / 16:4 / 2816` (`config_proxy_280m`) | `1280 / 20 / 20:4 / 3584` (`config_proxy_480m`) | `1536 / 24 / 24:6 / 4096` (`config_proxy_750m`) | **`2048 / 26 / 32:8 / 5632` (`config_1b_128k` ASLI)** |
| **Total Param (`Emb%` / `Otak Body`)** | **`281.1M`** (`35.8%` / **`180.4M`**) | **`479.8M`** (`26.2%` / **`354.0M`**) | **`745.6M`** (`20.3%` / **`594.6M`**) | **`1,373.8M`** (`14.7%` / **`1,172.4M`**) |
| **Rasio Otak vs Tes #2 (`85.3M`)** | **2.1×** otak v2 | **4.1×** otak v2 | **7.0×** otak v2 | **13.7×** otak v2 (**0% proxy gap!**) |
| **Sumber Data Disk `D:`** | Folder `.txt` siap pakai (`pilot_98k`, `6tier_98k`, `128k_natural`, `fresh_2026`, `korpus_bahasa`) — **~350 MB (~100M tok unik)** | `.txt` + dekode sebagian `.tok.zst` (`02e_parallel`, `04k..04n`) — **~2.0B tok unik (epoch ~1.0×!)** | `.txt` + `.tok.zst` Wave 1–8 (`corpus_175b` + `opsi1_103b`) — **~5.0B tok unik (epoch ~1.0×!)** | Full pipeline Disk `D:` (`260b_128k` supply `219B` unik, **epoch 1.0×**) |
| **Token Latih (`Warm + Arm`)** | `450M` Warm + `3 × 150M` Arm = **`0.90B` total** (`3.3×` tok/body) | `1.50B` Warm + `3 × 0.50B` Arm = **`3.00B` total** (`5.7×` tok/body) | `4.00B` Warm + `2 × 1.00B` Arm = **`6.00B` total** (`8.4×` tok/body) | **Smart Live-Branch:** `12B` Warm *(awal run produksi 1B!)* + cabang **`2 × 1.5B..3.0B`** (`12.8×` tok/body) |
| **Fase Konteks Diuji** | `4K` (2 bahasa/window CrossIC) | **`4K → 8K → 16K`** (**3–6 bahasa sekaligus**/window QID!) | **`4K → 8K → 16K → 32K`** (termasuk multi-file code & buku!) | **`4K → 8K → 16K → 32K → 64K`** (identik kurikulum `260b_128k`) |
| **Dosis Alignment Diuji** | `10%` (`A0` vs `B1` vs `C2`) | `10%` (`A0` vs `B1` vs `C2`) + cek dosis **`4.8%`** | Adu final pemenang pada **dosis produksi `4.8%`** vs `8%` | Verifikasi final resep pemenang pada **dosis produksi `4.8%`** |
| **Throughput & GPU** | `~55K tok/s` (`1× RTX 5090`, FP8, `selective`) | `~32K tok/s` (`1× RTX 5090`, FP8, `selective`) | `~22K` (`1× 5090`) atau `~36K` (`2× 5090` DDP) | `13.6K` (`1× 5090`) atau `21.1K` (`2× 5090`) atau `~42K` (`4× 5090`) |
| **Estimasi Waktu & Biaya** | **~4.8 jam ≈ `$1.92`** *(MUAT di saldo `$3.84`!)* | **~26 jam ≈ `$10.50`** *(2-Arm `$8.75`)* | **~47–76 jam ≈ `$30–$45`** | **Biaya inkremental cabang saja (`2×1.5B..3B`): `$25–$49`** *(Warm `12B` tidak terbuang karena itu awal run produksi `260B`!)* |

### Apa yang SECARA OBJEKTIF Terbuka & Masih Terbatas di Tiap Level?

| Kemampuan CLKT | **Level 1: SMALL (`281M`)** | **Level 2: MEDIUM (`480M`)** | **Level 3: LARGE (`746M`)** | **Level 4: MAX (`1.37B` Asli)** |
| :--- | :--- | :--- | :--- | :--- |
| **1. Source Acquisition (Hafal di bahasa sumber)** | Kuat (`~75–88%` MC10, `~50–68%` EM) | Sangat Kuat (`~85–94%` MC10, `~68–82%` EM) | Mendekati penuh (`~90–97%` MC10, `~78–90%` EM) | Penuh (`~93–99%` MC10, `~85–94%` EM) |
| **2. Track 1 (`shared_anchor` lintas 13 domain)** | **Terdeteksi jelas** di NLL & MC10 (`+6 s.d. +15` poin vs `A0`) | **Kuat** di MC10 (`+12 s.d. +22` poin) & Greedy EM mulai naik nyata | **Sangat kuat** di MC10 & Greedy EM bebas di semua 6 aksara | **Produksi penuh** di semua 30 arah & 13 domain |
| **3. Track 2 (`cross_script` + Alias Replay)** | Mulai terangkat (`+4 s.d. +10` poin MC10 vs `A0`, jauh lebih baik dari v2) | **Terbukti jelas** di MC10 (`+8 s.d. +18` poin) & mulai tembus Greedy EM | **Tembus Greedy EM lintas aksara** (`EN↔JA/KO/ZH/AR`) tanpa tag `<\|translate\|>` | **Tinggi & stabil** bahkan untuk entitas baru 13 domain |
| **4. Track 3 (`conceptual` non-angka, mis. warna/material/patogen)** | **Terbatas:** baru terlihat di ΔNLL & sedikit MC10 (`+2..+7` poin); EM masih tipis | **Mulai muncul nyata** di MC10 (`+6..+14` poin) & Format-SFT EM | **Terbuka kuat** baik di MC10 maupun Greedy EM parafrasa | **Transfer semantik sejati** termasuk parafrasa & komposisi |
| **5. Multi-Bahasa 6-Way Serentak (`16K+`)** | **Belum diuji** (terbatas `4K`, max 2 bahasa/window) | **AKTIF (`4K → 8K → 16K`)** — 3–6 bahasa sekaligus dalam 1 window QID! | **AKTIF (`4K → 32K`)** — buku & repo kode utuh + 6-way QID | **AKTIF (`4K → 64K/128K`)** — 100% sesuai kurikulum `260B` |
| **6. Retensi 13 Domain (`Code/Math/Cybersec/#13`)** | Terukur sebagai *early warning* (domain kecil masih ~25–50M tok) | **Akurat & representatif** (tiap domain 75M–300M tok unik!) | **Sangat presisi** (`< 0.5%` sensitivitas regresi per-domain) | **Final sign-off produksi** |
| **7. Keterbatasan Jujur Level Ini** | Tidak bisa diharapkan menghasilkan free-generation mulus lintas aksara tanpa Format-SFT; hanya untuk **menyaring pemenang `A0` vs `B1` vs `C2`** | Masih butuh skala `LARGE`/`MAX` untuk penalaran multi-hop lintas bahasa; tapi sudah cukup untuk mengunci resep alignment & dosis! | Biaya `$30–$45` & waktu ~2–3 hari; tidak melanjut ke `260B` | Butuh komitmen awal fase produksi `1.37B` (`12B` tok pertama) |

> [!TIP]
> **Rekomendasi Strategi Paling Objektif & Hemat Uang (Bertahap, Tidak Langsung Bakar Budget):**
> 1. Mulai dari **Level 1 (`SMALL 281M`, `~$1.92`)** memakai saldo sisa **`$3.84`** yang sudah ada — tujuannya menyaring `A0` vs `B1 (Pure CrossIC-PT)` vs `C2 (Hybrid)` pada **13 domain Disk `D:`** + memverifikasi seluruh perbaikan pipeline (`alias replay`, `fertility parity`, `kuota ±0.5%`, `3 Track`).
> 2. Jika pemenang Level 1 lolos gerbang `95% CI > 0` dan kamu siap lanjut ke validasi skala serius sebelum full training `1.37B`: naik ke **Level 2 (`MEDIUM 480M`, `4K → 16K`, `~$8.75–$10.50`)** untuk membuktikan *multi-way 6-language 16K CrossIC-PT*, Track 2/3, dan dosis produksi `4.8%`!
> 3. **Lewati Level 3 (`LARGE`)** jika Level 2 sudah konklusif (`2 seed` lulus) → langsung terapkan **Level 4 (`MAX 1.37B Live Branch`)** sebagai cabang uji dari `12B` token pertama full training `1.37B` kamu (**nol warm-start yang terbuang!**).

---

## 4. Rencana Detail Step-by-Step (Bahasa Gampang: Dulu vs Baru)

Setiap langkah di bawah berlaku untuk **semua level (`SMALL` sampai `MAX`)**, hanya parameter `--tier small|medium|large|max` yang mengubah ukuran model & jumlah token!

### Step 0 — Konfigurasi Model & Kontrak `PLAN_03`
- **Sebelumnya (Tes #1 & #2):** Cuma ada `config_proxy_120m.json` (`53M` otak) dan `config_proxy_160m.json` (`85M` otak), dan skrip evaluasi dulu memakai `--allow_below_threshold` (error bisa lolos diam-diam).
- **Di Plan Baru v3:**
  - Tambahkan 3 config eksperimen bertingkat (`config_proxy_280m.json`, `config_proxy_480m.json`, `config_proxy_750m.json`) tanpa menyentuh `config_1b_128k.json` (yang dipakai langsung di Level `MAX`).
  - Semua biner CUDA sudah menyertakan **6 bug fix live GPU** dari verifikasi Paket 3 hari ini (`racecheck 0/0`, `min_max_fp16`, kuota CLKT `±0.5%`, `_final` hanya ditulis jika kuota lulus, `bench_committed.py` multi-rank).

### Step 1 — Tarik & Susun Data **13 Domain dari Disk `D:`** (Jalan di Desktop Windows!)
- **Sebelumnya (Tes #2):** Builder hanya baca 2 file prosa umum (`12 MB/lang`), jembatan cuma `135` pasang/arah (diulang 45×), bahasa dibagi rata MB (AR/KO kekurangan konten), dan fakta uji cuma geografi/angka.
- **Di Plan Baru v3 (`scripts/build_clkt_v3_13domains_from_d.py` — dijalankan di Desktop Windows yang ada Disk `D:`):**
  1. **Tarik Korpus 13 Domain Sesuai Proporsi `5D_PLAN.md` Stage 0 & Fertilitas 6 Bahasa:**
     - Builder otomatis membaca dari `D:\transformer_175b_data\` (`corpus_clean_pilot_98k`, `corpus_6tier_balanced_98k`, `corpus_128k_natural`, `fresh_2026_corpus`, dan khusus `MEDIUM/LARGE/MAX` juga stream-decode `.tok.zst` dari `corpus_175b` & `corpus_opsi1_103b` dengan `corrupt_skip` guard!) serta `D:\korpus_bahasa\data\korpus\` (Domain #13, strict cap `≤ 3.5×` epoch).
     - Membagi porsi bahasa per domain mengikuti fertilitas `vocab_10` (`EN 23.4%, AR 20.6%, KO 15.7%, JA 15.0%, ZH 13.9%, ID 11.4%`) dan mencatat laporan eksak `domain_13_audit.json` (byte, token, jumlah dokumen, epoch per domain & per bahasa — gagal otomatis jika ada 1 domain saja yang kosong!).
  2. **Tarik Jembatan Kaya 30 Arah (Minimal `800–2.000` Dokumen/Pasang per Arah!):**
     - **Untuk `B1` (Pure CrossIC-PT, 0% `<|translate|>`):** Ambil artikel comparable asli manusia dari `wiki_qid_comparable_6lang.txt` + `cybersec_defensive_2026/mixed/wiki_qid_cybersec_6lang.txt` + `owasp_parallel_6lang.txt` + `mdn_docs` + `progit` + `WikiMatrix` comparable. Potong per **`320` token** (di `4K`) / **`384–448` token** (di `8K–16K`) pakai `render_crossic_pt_chunks()` yang sudah divalidasi `<= SWA/2` dengan **rotasi bahasa pembuka merata di 30/30 arah** (`non_en_direct >= 40%`).
     - **Untuk `C2` (Hybrid 6% CrossIC-PT + 4% Parallel/Code-Switch):** Gabungkan 6% CrossIC-PT di atas + 4% pasangan paralel alami (`02e_multilingual_parallel` WikiMatrix/TED/OPUS Non-EN + *benign* relasi multi-domain dunia nyata yang **100% terpisah** dari fakta uji!) — repetisi jembatan turun dari **45× (v2) menjadi hanya ~3–6×**!
     - **Untuk `A0` (Kontrol Monolingual Terpisah):** Memakai **kalimat/paragraf jembatan yang 100% sama persis**, tapi dipisah per bahasa di folder masing-masing sehingga **tidak pernah bersebelahan lintas bahasa** dalam 1 window.
  3. **Bangun Bank Fakta Uji Terkontrol **Multi-Domain (Mencakup Karakteristik 13 Domain!)** — 540 Exposed + 90 Unseen + 30 Positive Control:**
     - **Distribusi Domain Fakta (bukan cuma gunung & sungai lagi!):**
       - *Medicine (`medicine_applied`):* dosis obat / tahun isolasi patogen / organ target fiktif (e.g., `Compound ZAL-412`, `340 mg`, *liver/hati/肝臓/간/肝脏/الكبد*).
       - *Cybersec (`cybersec_standards`):* `CVE-2099-XXXX`, nomor port protokol fiktif, jenis serangan/cipher fiktif.
       - *Natural Sciences (`natural_sciences`):* isotop/mineral/observatorium/konstanta fiktif.
       - *Social/Law/Finance (`social_law_finance`):* undang-undang/pasal/tahun ratifikasi/sektor fiktif.
       - *Code/Docs (`code_docs`) & Math/Edu (`math_reasoning`/`edu_textbooks`):* versi rilis library/flag/teorema fiktif.
       - *Humanities/Books/Geography (`humanities_culture`/`books_literature`/`web_news`/`unknown`):* penulis/tahun terbit/warna lambang/ketinggian/sungai fiktif.
     - **3 Track Evaluasi Terpisah (Bisa Dianalisis Satu-Persatu!):**
       - **Track 1 (`shared_anchor`, 210 fakta):** Nama entitas sama di 6 aksara (`ZAL-412`, `CVE-2099-7104`), nilai angka.
       - **Track 2 (`cross_script_linked`, 210 fakta):** Nama entitas beda aksara + kamus alias murni (0 nilai fakta!).
       - **Track 3 (`conceptual_value`, 120 fakta):** Jawaban berupa **kata konsep yang HARUS diterjemahkan lintas 6 bahasa** (warna, organ, material, elemen, jenis serangan) dengan 10 kandidat MC10 sejenis!
     - **8 parafrasa beragam per fakta** di bahasa sumber saja, **`fact_max_repeats = 18` terkunci**, **30 Positive Control** (diajarkan di 6 bahasa untuk ukur *ceiling*), **90 Unseen Control** (tidak pernah muncul sama sekali).
  4. **Audit Kebocoran Ketat (`audit_crosslingual_leakage.py`) + Kemas Bundle `.tar.gz`:**
     - Wajib `0 confirmed_leaks` & `0 quarantined` sebelum dikemas menjadi bundle siap unggah ke Vast.ai (deduplikasi file prosa/domain yang sama via symlink agar ukuran unggah sekecil mungkin!).

### Step 2 — Shared Warm-Start 13 Domain (Berhenti di *Stable Plateau*, Belum Decay!)
- **Sebelumnya:** Warm-Start selesai sampai LR habis (`0`), baru di-fork.
- **Di Plan Baru v3:**
  - Latih **1× Shared Warm-Start** pada **13 domain Disk `D:` + kamus alias Track 2 (`2.5%`, 0 nilai fakta)** dengan jadwal WSD, tetapi **ambil checkpoint fork di fase *Stable Plateau*** (sebelum decay dimulai):
    - `SMALL`: `450M` tok (`4K`)
    - `MEDIUM`: `1.50B` tok (`1.1B` @`4K` + `0.25B` @`8K` + `0.15B` @`16K`, adaptasi RoPE sebelum fork!)
    - `LARGE`: `4.00B` tok (`4K → 8K → 16K → 32K`)
    - `MAX`: `12.0B` tok dari run produksi `1.37B` yang sesungguhnya!
  - Menggunakan optimasi penuh yang sudah terverifikasi: `--fp8`, `--optimizer muon`, `--grad_ckpt selective`, `--global_batch_tokens 131072` (atau `262144` di `LARGE/MAX`), `--reuse_host_buffers --h2d_split_oversize --enable_token_cache`.

### Step 3 — Fork Arm Kausal (`A0` vs `B1` vs `C2`) dengan Alias Replay & Kuota Eksak `±0.5%`
- **Sebelumnya:** Alias Track 2 hilang di Stage 3 (lupa!), kuota fakta meleset `-25%` s.d. `+51%`.
- **Di Plan Baru v3:**
  - Semua Arm bercabang dari checkpoint *Stable Plateau* yang **100% identik** via `--init_from`, lalu menjalani **WSD annealing decay bersih** di akhir Arm!
  - **100% identik di semua Arm:**
    - Prosa & teknis **13 domain** (proporsi identik)
    - **Fakta terkontrol 540 fakta × 8 parafrasa** (`fact_max_repeats=18` terkunci, diverifikasi oleh `check_capacity()` & kuota `±0.5%`!)
    - **Alias Replay Track 2 (`1.2%`, 0 nilai fakta)** — aktif sepanjang Stage 3 di **semua Arm** agar Track 2 tidak mengalami amnesia!
    - **Positive Control (`0.3%`, 30 fakta 6 bahasa)** — mengukur batas atas (*ceiling*).
  - **Hanya 10% Stream Alignment yang dibedakan:** `A0` (Monolingual Terpisah) vs `B1` (Pure CrossIC-PT SWA-Aware, 0% `<|translate|>`) vs `C2` (Hybrid 6% CrossIC-PT + 4% Parallel/Code-Switch).
  - *(Khusus `MEDIUM`/`LARGE`/`MAX`):* Pada `8K`/`16K`, `B1` dan `C2` mengaktifkan **CrossIC-PT multi-way (3–6 bahasa sekaligus dalam satu window QID)**, yang sebelumnya belum pernah teruji di `4K`!

### Step 4 — Evaluasi GPU Cepat (`infer_gpu.py`) + **Audit Retensi 13 Domain**
Berjalan di GPU (~5–15 menit total) dengan **`PLAN_03` strict gate** (0 error diabaikan, grader anti-negasi aktif):
1. **Continuous Target NLL (`-log p(gold)`):** Dilaporkan pada *shared-known intersection* (fakta yang sama-sama dikuasai `A0` & kandidat) **DAN** *unconditional* (semua 540 fakta) — mencegah bias penyebut.
2. **MC10 Accuracy (10 pilihan, acak = 10%):** Dipecah per **Track (1, 2, 3)**, per **Domain (Medicine, Cybersec, Science, Law, Code/Math, Humanities/Geo)**, per **30 arah bahasa (termasuk 20 arah Non-EN)**, + *Positive Control (Ceiling)* + *Unseen Control*.
3. **Strict Greedy EM + Combined Language Compliance:** Pada prompt `completion` standar **DAN** `completion_paraphrased` (uji ekstraksi *Allen-Zhu & Li*).
4. **Evidence-QA Multi-Context (`4K` di Small; `4K + 16K` di Medium; `4K + 16K + 32K` di Large/Max).**
5. **BARU — 13-Domain Validation Loss / NTP Retention Gate:** Mengukur held-out perplexity / NTP di **masing-masing dari 13 domain** (termasuk `code_docs`, `math_reasoning`, `cybersec_standards`, `medicine_applied`, `unknown_other`) — kandidat **DITOLAK** jika merusak salah satu domain inti lebih dari `> 1.5%`!
6. **Opsional — Probe Format-SFT Disjoint (100 contoh QA lintas 6 bahasa, 0 entitas holdout):** Dilaporkan terpisah (`Base` vs `Post-Format-SFT`) untuk mengukur pengetahuan laten yang belum keluar saat *greedy generation*.

### Step 5 — Verifikasi Anti-Bias & Promosi Statistik (2-Pass Self-Critique Check)
- **Pass ke-2 Audit Objektif — 4 Hal yang Harus Kita Waspadai agar Tidak Menipu Diri Sendiri:**
  1. *Jangan campur fakta Track 1/2/3 dalam satu skor tunggal:* Jika hanya Track 1 (angka) yang naik tapi Track 2 (lintas aksara) & Track 3 (konsep non-angka) datar, laporkan apa adanya sebagai **"transfer jangkar angka saja"**, bukan "transfer konsep penuh".
  2. *Waspadai `unseen` naik:* Jika `unseen` MC10 > `13%` atau Greedy > `3%`, hentikan klaim dan audit kebocoran / bias kandidat.
  3. *Waspadai `A0` vs `C2` trade-off di `code_docs` & `math_reasoning`:* Karena 10% alignment mengambil ruang token dari domain lain, **13-Domain Retention Gate** wajib mengecek apakah `code_docs` dan `math_reasoning` tetap aman (dan di Level `MEDIUM`/`LARGE` wajib validasi ulang pada dosis produksi `4.8%`!).
  4. *1 seed (`seed=42`) = Screening, minimal 2 seed (`seed=42, 43`) = Konfirmasi:* Jangan promosikan pemenang ke full training `260B` hanya dari 1 seed tipis — pakai bootstrap 95% CI terkelompok per entitas (`540` fakta) + replikasi `seed=43` pada pasangan pemenang vs kontrol.

---

## 5. Peta Jalan Eksekusi Bertahap (Dari Saldo `$3.84` Sekarang → Full Training `1.37B`)

```mermaid
flowchart LR
  S1["Level 1: SMALL 281M\n13 Domain Disk D:\nA0 vs B1 vs C2 (~$1.92)"] -->|"Pemenang 95% CI > 0\n& 13-Domain Retensi OK"| S2["Level 2: MEDIUM 480M\n4K->16K 6-Way CrossIC\nDosis 10% vs 4.8% (~$9-$11)"]
  S2 -->|"Tembus Track 2 & 3\n+ 2-Seed Konklusif"| S4["Level 4: MAX 1.37B ASLI\nCabang dari 12B Live Run\n(0% Warm-Start Terbuang!)"]
  S2 -->|"Jika hasil tipis / perlu\nuji Greedy EM murni"| S3["Level 3: LARGE 746M\n4K->32K Emergence Check\n(~$30-$45)"]
  S3 --> S4
```

### Langkah Berikutnya — Konfirmasi Pilihan Kamu:
1. **Level mana yang mau kita siapkan & jalankan pertama kali?**
   - **Rekomendasi utama:** Bangun **1 skrip universal (`scripts/build_clkt_v3_13domains_from_d.py` + `scripts/run_clkt_proof_v3.sh`)** yang mendukung `--tier small|medium|large|max`, lalu kita jalankan **Level 1 (`SMALL 281M`, 13 domain Disk `D:`, 3 Arm `A0/B1/C2`, `~$1.92`)** dulu pakai saldo sisa `$3.84`!
   - Atau kamu mau langsung target **Level 2 (`MEDIUM 480M`, `~$9–$11`)** setelah top-up?
2. **Alur Desktop Windows (Disk `D:`) → Vast.ai:** Karena data Disk `D:` ada di PC Desktop kamu, apakah kamu ingin saya siapkan dulu **skrip builder + config `280m/480m/750m` + unit test kontraknya di repo ini** agar kamu tinggal `git pull` di Desktop Windows, jalankan 1 perintah build bundle 13-domain dari Disk `D:`, lalu upload ke Vast.ai?
3. **Probe Format-SFT 100 contoh disjoint:** Setuju kita sertakan sebagai sub-evaluasi terpisah di akhir Step 4?
