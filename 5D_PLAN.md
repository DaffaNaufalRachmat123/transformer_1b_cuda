# 5D Plan — Cross-Lingual Knowledge Transfer

Target kedua rencana: model 1.37B dapat menjawab pertanyaan dalam EN, JA, ID, KO, ZH, atau AR tentang fakta yang dipelajari hanya dalam salah satu bahasa lain. Contoh: fakta fiksi ilmiah hanya muncul dalam EN saat pretraining, lalu model menjawab dalam JA tanpa dokumen sumber di prompt. Ini berbeda dari menerjemahkan konteks yang diberikan saat inferensi.

Pilih **satu** anggaran total, bukan 180B + 220B. B = miliar token non-padding yang diproses, termasuk paparan ulang. Semua kuota adalah usulan eksperimen tanpa distilasi dari LLM teacher. Lihat [audit dan panduan implementasi](CROSS_LINGUAL.md).

### Lima dimensi yang berlaku untuk kedua rencana

| Dimensi | Kebijakan |
|---|---|
| Token | Hitung token aktual setelah tokenisasi, deduplikasi, packing dan masking. Laporkan token unik, token terpapar dan token target loss secara terpisah. |
| Bahasa | Jaga paritas kapasitas semantik 6 bahasa (`EN, ID, ZH, JA, KO, AR`) berdasarkan fertilitas terukur `vocab_10` (`AR 1.737× > KO 1.327× > JA 1.267× > ZH 1.176× > ID 1.015× ≥ EN 1.000×`) dengan EN anchor `24.2% → 21.6% → 19.2%` (rata-rata `23.4%`) dan seluruh 6 bahasa dijaga pada `1.13×–1.21×` epoch unik. Tandai kode netral dan teks multibahasa secara terpisah. |
| Domain | Gunakan taksonomi **13 domain resmi (12 Domain Standar Industri + `unknown_other`)**: `edu_textbooks`, `web_news`, `code_docs` (`34.50B / 13.27%`), `math_reasoning` (`24.20B / 9.31%`), `natural_sciences` (`15.05B`), `books_literature` (`16.15B`), `social_law_finance` (`11.70B`), `medicine_applied` (`12.00B`), `qa_forum_dialog`, `humanities_culture`, `cybersec_standards` (flagship specialty `13.50B / 5.19%`), `parallel_bridges` (`11.70B / 4.50%`, front-loaded S0 `4.80%`), dan `unknown_other` (`14.20B / 5.46%`, termasuk merge `D:\korpus_bahasa`). Terapkan *3-Stage Domain Shifting* (`HQ`, `code`, `math` naik bertahap saat mid-training & WSD annealing; `web_news` dijaga `≥ 9.6%` anti-forgetting). |
| Context | Naikkan batas `4K → 8K → 16K → 32K → 64K → 128K` secara bertahap pada **100% Peak LR** (`p0..p5`, adaptasi penuh `theta=5.0M` selesai SEBELUM decay), diikuti **25B WSD Decay Annealing** (`p6 anneal_16k` + `p7 anneal_128k` dengan `theta=5.0M` konstan). Pertahankan campuran anti-forgetting ~50% dokumen panjang asli (`64K–128K+` uncut: buku Wikisource/DOAB + multi-file repo kode `stackv2`) + ~50% dokumen pendek/menengah. |
| Alignment | Sampel hubungan berarah sumber → target, entitas, dan jenis tugas. Uji semua 30 arah termasuk pasangan non-EN. |

## Bagian 1 — Rencana 180B

Gunakan sebagai pilot utama. [Masterplan 180B](PLAN_180B_6LANG_ALL_LATEST.md) pada `a449a9d` adalah pembanding. Kontrol 5% dan kandidat 10% hanya menukar general dengan alignment satu sama lain. Membandingkan langsung dengan masterplan juga mengubah porsi domain dan kode.

| Komponen | Masterplan | Kontrol 5% | Kandidat 10% | Porsi kandidat |
|---|---:|---:|---:|---:|
| General enam bahasa | 53B | 54B | 45B | 25% |
| Pengetahuan global | 85.5B | 81B | 81B | 45% |
| Kode | 34.5B | 36B | 36B | 20% |
| Alignment | 7B | 9B | 18B | 10% |
| **Total** | **180B** | **180B** | **180B** | **100%** |

**Alignment 18B:** 6B teks paralel, 4B artikel Wikipedia terkait, 3B dokumen multibahasa berselang, 2B entitas dan terminologi, 2B QA lintas bahasa, 1B code-switching alami. Untuk kontrol, gunakan setengah setiap kuota.

| Batas context | 4K | 8K | 16K | 32K | 64K | 128K | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Semua token (B) | 117 | 27 | 14.4 | 10.8 | 7.2 | 3.6 | 180 |
| Termasuk alignment 10% (B) | 11.7 | 2.7 | 1.44 | 1.08 | 0.72 | 0.36 | 18 |

## Bagian 2 — Rencana 220B

Alternatif dengan tambahan 40B terhadap kandidat 180B. Pertahankan rasio empat komponen dan fase agar efek penambahan token lebih mudah dibandingkan. Ini target dari awal training; melanjutkan checkpoint 180B setelah annealing memerlukan eksperimen jadwal learning rate tersendiri.

| Komponen | Kontrol 5% | Kandidat 10% | Porsi kandidat | Delta kandidat vs 180B |
|---|---:|---:|---:|---:|
| General enam bahasa | 66B | 55B | 25% | +10B |
| Pengetahuan global | 99B | 99B | 45% | +18B |
| Kode | 44B | 44B | 20% | +8B |
| Alignment | 11B | 22B | 10% | +4B |
| **Total** | **220B** | **220B** | **100%** | **+40B** |

**Alignment 22B:** 7.33B teks paralel, 4.89B artikel Wikipedia terkait, 3.67B dokumen multibahasa berselang, 2.45B entitas dan terminologi, 2.44B QA lintas bahasa, 1.22B code-switching alami (pembulatan agar total tepat). Untuk kontrol, gunakan setengah setiap kuota.

| Batas context | 4K | 8K | 16K | 32K | 64K | 128K | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Semua token (B) | 143 | 33 | 17.6 | 13.2 | 8.8 | 4.4 | 220 |
| Termasuk alignment 10% (B) | 14.3 | 3.3 | 1.76 | 1.32 | 0.88 | 0.44 | 22 |

### Aturan bersama untuk 180B dan 220B

Fase menggunakan 65/15/8/6/4/2% dari total. Baris alignment adalah bagian dari setiap fase, bukan tambahan. Hitung setiap paparan tepat sekali meskipun dokumen punya beberapa label. QID yang sama menunjukkan topik terkait, bukan jaminan terjemahan atau kesetaraan fakta. Verifikasi kualitas, lisensi dan ketersediaan sebelum menetapkan kuota. Bila data tambahan tidak cukup beragam, pilih anggaran lebih kecil daripada mengejar 220B lewat pengulangan.

### Tahapan implementasi kedua rencana

1. **Inventaris dan split.** Simpan `group_id`, `source_id`, `src_lang`, `tgt_lang`, `domain`, `task`, panjang token, kualitas dan asal data. Pisahkan kelompok dokumen terkait sebelum packing. Sisihkan fakta uji dari semua bridge, QA dan terjemahan; hanya paparan monolingual yang ditentukan boleh masuk training.
2. **Bangun contoh berpasangan.** Hubungkan alias entitas, istilah dan teks paralel dua arah. Untuk QA, gunakan bukti dalam A, pertanyaan dan jawaban dalam B. Pastikan jawaban didukung bukti. Gunakan fakta latihan berbeda dari fakta evaluasi.
3. **Packer dan trainer.** Mulai dengan causal next-token loss. Pertahankan urutan sumber → target dalam satu jendela perhatian tanpa reset di tengah pasangan. Hindari pemotongan target; untuk QA terarah, uji loss hanya pada jawaban. Contrastive loss opsional setelah baseline terukur.
4. **Sampler.** Pilih fase, kelompok korpus, pasangan bahasa yang tersedia, jenis tugas dan panjang aktual. Batasi pengulangan per kelompok. Catat realisasi token dan pasangan utuh per arah. Jika kuota tidak tercapai, laporkan defisit dan alihkan ke data berkualitas yang tersedia.
5. **Pilot.** Bandingkan data tak berpasangan dengan data yang sama dalam pasangan utuh pada budget setara. Lalu bandingkan 5% vs 10% alignment dengan mengurangi general. Samakan tokenizer, langkah, anggaran, distribusi panjang dan seed sejauh mungkin. Ukur dampak pengurangan general secara terpisah.
6. **Skalakan berdasarkan hasil.** Perluas hanya jika transfer membaik tanpa regresi berarti pada kemampuan monolingual, domain dan short context. Ukur biaya per fase sebelum menaikkan context.

### Evaluasi dan kriteria keputusan kedua rencana

- Siapkan fakta terkontrol dengan nama dan atribut unik. Untuk setiap fakta, masukkan pernyataan hanya dalam A; tahan semua pertanyaan evaluasi dan audit kebocoran lintas bahasa termasuk alias. Sertakan kontrol fakta yang tidak pernah dilatih untuk mengukur tebakan.
- Uji closed-book dalam A dan lima bahasa lain secara independen, tanpa riwayat percakapan atau retrieval. Nilai kebenaran semantik dengan alias yang diterima serta kepatuhan bahasa jawaban secara terpisah.
- `Transfer(A→B) = benar di A dan B / benar di A`. Laporkan penyebut, N/A bila nol, akurasi absolut A dan B, rata-rata makro 30 arah, arah terlemah dan interval ketidakpastian. Bandingkan pula pada fakta yang dikuasai kedua model agar perubahan penyebut tidak menyesatkan.
- Uji QA dengan bukti A di prompt secara terpisah untuk setiap panjang konteks. Keberhasilan membaca bukti tidak membuktikan transfer closed-book.
- Pilih konfigurasi termurah yang meningkatkan transfer dibanding baseline pada pilot berulang. Tetapkan toleransi regresi dan batas biaya sebelum eksperimen penuh.

---

## Bagian 3 — Strategi Pengumpulan & Penyeimbangan Data Aktual (Plan v3.5 — Implementasi `260b_128k`)

Strategi pengumpulan data aktual pada Disk `D:` dirancang berdasarkan riset LLM multilingual `1B–7B` (**He et al. ACL 2025**, **UniMax ICLR 2023**, **Muennighoff et al. NeurIPS 2023**, **Hu et al. NAACL 2025**, **Liu et al. EMNLP 2025**, **Gaber et al. 2025**, **CrossIC-PT 2025**, **EuroLLM-1.7B**, **SmolLM3-3B**, **MiniCPM-2.4B-128K**, dan **OLMo 2 / Dolmino**). Total anggaran dinaikkan bersih ke **`260.00B` (`260b_128k`)** agar **0 token dikurangi dari 6 domain lain (`edu_textbooks 42.75B`, `web_news 46.55B`, `cybersec_standards 13.50B`, `unknown 14.20B`, `qa_forum_dialog 9.35B`, `humanities_culture 8.35B`)**, sambil menambal **5 domain yang sebelumnya kurang** (`math_reasoning +5.50B`, `code_docs +6.80B`, `parallel_bridges +4.65B` front-loaded S0, `books_literature +1.50B` 64K–128K non-EN, serta `natural_sciences/medicine/law +1.55B`) lengkap dengan **`+10.50B` tok98 supply unik baru (Wave 7–8)**.

### 3.1 Kebijakan Kebersihan, Provenansi, & Anti-Overfit Wajib
- **0% Distilasi LLM & 0% Machine Translation:** Seluruh korpus berasal dari dataset terbuka tulisan manusia asli (`UNGATED`, lisensi terbuka); sumber sintetis/MT (`maywell/korean_textbooks`, `FineWeb-Edu-Arabic-24M`, repo `R1-Distil`/`orca`/`magpie`), repo `GATED` (`Primus-*`), dan mirror salah bahasa (`pathcosmos/korean-pretrain-math` yang ternyata EN `open-web-math`) ditolak 100%.
- **0% Sensor NSFW / Judol / Topik:** Hanya sanitasi struktural **V4 7-layer** (UTF-8 valid tanpa `\ufffd`, 0 tag asing/distilasi, 0 control char, markdown fence ` ``` ` & `$$` tertutup, Bloom deduplikasi 64-bit, dan dekontaminasi holdout `2,368` probe).
- **Strict Per-Document Script/Language Gate:** Berlaku ketat pada seluruh 6 bahasa (`EN, AR, ZH, KO, JA, ID`).
- **Anti-Overfit Domain Spesialis & Long-Context Asli (`64K–128K+`):**
  - `cybersec_standards` (`13.50B`): ditopang **Wave 6 (`+3.50B` unik 6 bahasa)** → **`1.9×–2.4×` epoch/bahasa**.
  - `math_reasoning` (`24.20B`) & `code_docs` (`34.50B`): ditopang **Wave 7 (`+7.50B` unik = `3.50B` Math + `4.00B` Code w/ multi-file repo packer `32K–128K`!)** → epoch turun dari `~3.1×` (dan `7–10×` non-EN math!) menjadi **`~2.55×–2.65×`**.
  - `books_literature` (`16.15B`) & `natural_sciences/medicine/law` (`38.75B`): ditopang **Wave 8 (`+3.00B` unik = `Wikisource 5L` chapter-aggregator `64K–128K+` + `DOAB` + `PubMed`/`peS2o`/`LibreTexts`/`CaseLaw`/`Wikipedia 5L`)**.
  - `parallel_bridges` (`11.70B` = `4.50%`, front-loaded S0 `4.80%`): memanfaatkan `13.27B` paralel eksisting (`0.88×` epoch) + **40% paralel 30 arah + 30% *CrossIC-PT* interleaved 6 bahasa + 20% Entity Anchors/Code-Switching + 10% Evidence QA**.
  - `unknown` (`14.20B`): pool *long-tail* bersih `~17B–25B` (`≤ 0.8×` epoch) + `D:\korpus_bahasa` (capped `≤ 3.5×`).

### 3.2 Target Supply Unik 6 Bahasa (Paritas Fertilitas + EN Anchor `23.4%` pada `260b_128k`)

Setelah Reclaim Step 0 (`19` shard `02c/02d` `OTHER`-polluted `8.08 GiB` + `6` shard web EN generik `02b` `3.54 GiB` = **`+11.62 GiB`** pulih) dan 8 Wave (`+112.46B` tok98 total baru, sisa **`~15.06 GiB` FREE** di Disk `D:`):

| Bahasa | Fertilitas (`vocab_10`) | Supply v3.4 (Post W1–W6) | Prune Step 0 (`02c/02d/02b`) | Wave 7 (`Math+Code`) | Wave 8 (`Books+STEM`) | **Supply Unik Akhir** | Budget `260b_128k` | **Implied Epoch** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **EN** | `1.000×` | 50.70B | `-3.04B` | `+3.70B` | `+1.00B` | **52.36B** | 60.85B (23.40%) | **1.16×** |
| **AR** | `1.737×` | 43.73B | `-1.05B` | `+0.86B` | `+0.53B` | **44.07B** | 53.42B (20.55%) | **1.21×** |
| **KO** | `1.327×` | 33.05B | `0.00B` | `+0.78B` | `+0.43B` | **34.26B** | 40.85B (15.71%) | **1.19×** |
| **JA** | `1.267×` | 31.53B | `0.00B` | `+0.78B` | `+0.28B` | **32.59B** | 39.06B (15.02%) | **1.20×** |
| **ZH** | `1.176×` | 29.49B | `-0.98B` | `+0.77B` | `+0.55B` | **29.83B** | 36.20B (13.92%) | **1.21×** |
| **ID** | `1.015×` | 25.43B | `0.00B` | `+0.61B` | `+0.21B` | **26.25B** | 29.62B (11.39%) | **1.13×** |
| **TOTAL** | — | **213.93B** | **`-5.07B`** *(+7.26B OTHER dihapus)* | **`+7.50B`** | **`+3.00B`** | **219.36B** | **260.00B** | **1.19× avg (SEMUA ≤ 1.21×!)** |

### 3.3 Sumber Pengumpulan 8 Wave (`build_opsi1_103b_13domains.py` + `build_opsi1_v35_5dom_patch.py`)
1. **Wave 1 — AR (`04a_ar_hplt_hq` + `04b_ar_101b_fw2`, `29.28B` raw65):** `HPLT/HPLT2.0_cleaned/ara_Arab_1..5`, `ClusterlabAi/101_billion_arabic_words_dataset` (`offset=180`), `HuggingFaceFW/fineweb-2/arb_Arab` (`offset=18`).
2. **Wave 2 — ZH (`04c_zh_edu_hq` + `04d_zh_hplt_fw2`, `22.40B` raw65):** `opencsg/Fineweb-Edu-Chinese-V2.1/3_4`, `HPLT/HPLT2.0_cleaned/zho_Hans_1..2`, `HuggingFaceFW/fineweb-2/cmn_Hani` (`offset=60`).
3. **Wave 3 — KO (`04e_ko_edu_hq` + `04f_ko_hplt_fw2`, `18.79B` raw65):** `minpeter/fineweb-2-edu-korean-score-2`, `HPLT/HPLT2.0_cleaned/kor_Hang`, `HuggingFaceFW/fineweb-2/kor_Hang` (`offset=16`).
4. **Wave 4 — JA (`04g_ja_edu_books` + `04h_ja_hplt_fw2`, `18.21B` raw65):** `globis-university/aozorabunko-clean`, `hotchpotch/fineweb-2-edu-japanese`, `HPLT/HPLT2.0_cleaned/jpn_Jpan_1..2`, `HuggingFaceFW/fineweb-2/jpn_Jpan` (`offset=50`).
5. **Wave 5 — ID (`04i_id_hplt_edu` + `04j_id_news_fw2`, `15.23B` raw65):** `cloverx-id/loomy-repository-indonesian-edu-text`, `HPLT/HPLT2.0_cleaned/ind_Latn_1..4`, `HuggingFaceFW/fineweb-2/ind_Latn` (`offset=18`).
6. **Wave 6 — Cybersec 6-Bahasa (`04k_cybersec_6lang_hq`, `3.65B` raw65 / `+3.50B` tok98):** `cais/wmdp-corpora` (MIT), `common-pile/stackexchange_filtered`, `common-pile/arxiv_papers_filtered`, `HuggingFaceFW/fineweb-edu`, `Fineweb-Edu-Chinese 4_5`, + slice cybersec 6 bahasa `HPLT2.0`/`101B-Arabic`/`FineWeb-2`.
7. **Wave 7 — Math + Code 6-Bahasa (`04l_math_6lang_hq` `+3.50B` + `04m_code_6lang_hq` `+4.00B` = `+7.50B` tok98 / `6.90 GiB`):** `HuggingFaceTB/finemath/finemath-4plus`, `open-web-math/open-web-math`, `common-pile/arxiv_papers_filtered` (`math.*`), `common-pile/stackv2_edu_filtered` (**Repo-Level Multi-File Packer `32K–128K`!**), `common-pile/github_archive_filtered`, + **Single-Pass Non-EN Math+Code Router** pada `Fineweb-Edu-Chinese 4_5`, `fineweb-2-edu-ko/ja`, `wikimedia/wikipedia` 5L, dan `HPLT2.0` untouched.
8. **Wave 8 — Books 64K–128K + Peer-Reviewed STEM/Med/Law (`04n_books_stem_6lang_hq`, `+3.00B` tok98 / `2.88 GiB`):** `wikimedia/wikisource` 5L non-EN (**Volume Chapter-Aggregator `64K–128K+`!**), `common-pile/doab_filtered`, `common-pile/pubmed_filtered`, `common-pile/peS2o_filtered`, `common-pile/libretexts_filtered`, `common-pile/caselaw_access_project_filtered`, `common-pile/regulations/v0`, `wikimedia/wikipedia` 5L non-EN (STEM/Medis/Hukum), + `Helsinki-NLP/opus-100/ar-zh`.
- **Domain #13 (`unknown`):** `98` file `.jsonl` `D:\korpus_bahasa\data\korpus` ter-merge & V4-sanitized (`0` defect, dibatasi `≤ 3.5×` epoch) + pool *long-tail* bersih 6 bahasa.

### 3.4 Jadwal 8-Fase `260b_128k` & *3-Stage Shifting + Front-Loaded CLKT* (`train_cuda.cu` + `pretrain_dataset.h/.cpp`)

| Fase | Rentang | `seq_len` | `ROPE_THETA_GLOBAL` | LR (`WSD 1-sqrt`) | Stage Shifting (9-Bucket Non-Overlapping) |
|---|---|---:|---:|---|---|
| `p0 base_4k` | `0B → 152B` (152.0B) | `4,096` | `500,000` | Warmup → Peak | **Stage 0 (Foundation + Front-Load CLKT):** `EN 0.150`, `AR 0.170`, `KO 0.123`, `JA 0.117`, `ZH 0.109`, `ID 0.095`, `Code 0.113`, `Math 0.075`, **`Mixed 0.048`** · `HQ 1.0× / Web 1.0×` |
| `p1..p4` | `152B → 222B` (70.0B) | `8K→64K` | `500K→2.5M` | **100% Peak** | **Stage 1 (Mid-Train):** `EN 0.095`, `AR 0.167`, `KO 0.121`, `JA 0.116`, `ZH 0.107`, `ID 0.093`, `Code 0.149`, `Math 0.111`, `Mixed 0.041` · `HQ 1.4× / Web 0.80×` |
| `p5 long_128k` | `222B → 235B` (13.0B) | `131,072` | **`5,000,000`** | **100% Peak** | **Stage 1 (128K Native):** Adaptasi RoPE `5.0M` selesai pada Peak LR penuh sebelum WSD decay |
| `p6 anneal_16k` | `235B → 250.5B` (15.5B) | `16,384` | **`5,000,000`** | **WSD Decay (`25B`)** | **Stage 2 (Annealing):** `EN 0.036`, `AR 0.154`, `KO 0.118`, `JA 0.113`, `ZH 0.105`, `ID 0.090`, **`Code 0.200`**, **`Math 0.144`**, `Mixed 0.040` · `HQ 2.2× / Web 0.50×` |
| `p7 anneal_128k` | `250.5B → 260B` (9.5B) | `131,072` | **`5,000,000`** | **WSD Decay → 0** | **Stage 2 (Final 128K Polish):** ~50% buku Wikisource/DOAB & multi-file repo kode `64K–128K+` + ~50% HQ pendek/menengah |

### 3.5 Matriks Target 4D (`Token × 6 Bahasa × 13 Domain × 8 Fase Context Size 4K–128K` = `260.00B` Exact)

#### A. Distribusi Token × 6 Bahasa × 8 Fase Context Size (`260.00B` Total)

| Fase (`seq_len`, Stage) | EN | AR | KO | JA | ZH | ID | **Total Fase** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p0 base_4k` (`4K`, Stage 0) | 38.13B | 30.55B | 23.36B | 22.32B | 20.69B | 16.95B | **152.00B** |
| `p1 mid_8k` (`8K`, Stage 1) | 5.72B | 5.57B | 4.26B | 4.08B | 3.78B | 3.09B | **26.50B** |
| `p2 long_16k` (`16K`, Stage 1) | 3.67B | 3.58B | 2.73B | 2.61B | 2.42B | 1.99B | **17.00B** |
| `p3 long_32k` (`32K`, Stage 1) | 3.13B | 3.05B | 2.33B | 2.23B | 2.07B | 1.69B | **14.50B** |
| `p4 long_64k` (`64K`, Stage 1) | 2.59B | 2.52B | 1.93B | 1.85B | 1.71B | 1.40B | **12.00B** |
| `p5 long_128k` (`128K`, Stage 1 Peak LR) | 2.81B | 2.73B | 2.09B | 2.00B | 1.85B | 1.52B | **13.00B** |
| `p6 anneal_16k` (`16K`, Stage 2 Decay) | 2.98B | 3.36B | 2.57B | 2.46B | 2.28B | 1.85B | **15.50B** |
| `p7 anneal_128k` (`128K`, Stage 2 Decay) | 1.82B | 2.06B | 1.58B | 1.51B | 1.40B | 1.13B | **9.50B** |
| **TOTAL 260B (Pangsa)** | **60.85B (23.40%)** | **53.42B (20.55%)** | **40.85B (15.71%)** | **39.06B (15.02%)** | **36.20B (13.92%)** | **29.62B (11.39%)** | **260.00B (100%)** |

#### B. Distribusi Token × 13 Domain × 3 Stage Shifting (`260.00B` Exact — 0 Pengurangan dari v3.4!)

| # | Kode Domain | Kelompok Loader | Stage 0 (`p0: 4K`, `152.0B`) | Stage 1 (`p1..p5: 8K–128K`, `83.0B`) | Stage 2 (`p6..p7: Anneal`, `25.0B`) | **Total 260B** | Pangsa (%) |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `edu_textbooks` | **HQ** | 23.40B (15.39%) | 14.35B (17.29%) | 5.00B (20.00%) | **42.75B** | 16.44% |
| 2 | `web_news` | **Web** | 31.20B (20.53%) | 12.95B (15.60%) | 2.40B (9.60%) | **46.55B** | 17.90% |
| 3 | **`code_docs`** *(+W7B)* | **Bucket `code/`** | 17.10B (11.25%) | 12.40B (14.94%) | **5.00B (20.00%)** | **34.50B** | **13.27%** |
| 4 | **`math_reasoning`** *(+W7A)* | **Bucket `math/`** | 11.40B (7.50%) | 9.20B (11.08%) | **3.60B (14.40%)** | **24.20B** | **9.31%** |
| 5 | **`natural_sciences`** *(+W8B)* | **HQ** | 8.15B (5.36%) | 5.20B (6.27%) | 1.70B (6.80%) | **15.05B** | **5.79%** |
| 6 | **`books_literature`** *(+W8A)* | **HQ** | 9.15B (6.02%) | 5.55B (6.69%) | 1.45B (5.80%) | **16.15B** | **6.21%** |
| 7 | **`social_law_finance`** *(+W8B)* | **HQ** | 7.30B (4.80%) | 3.60B (4.34%) | 0.80B (3.20%) | **11.70B** | **4.50%** |
| 8 | **`medicine_applied`** *(+W8B)* | **HQ** | 7.45B (4.90%) | 3.70B (4.46%) | 0.85B (3.40%) | **12.00B** | **4.62%** |
| 9 | `qa_forum_dialog` | **Web** | 6.50B (4.28%) | 2.45B (2.95%) | 0.40B (1.60%) | **9.35B** | 3.60% |
| 10 | `humanities_culture` | **HQ** | 5.85B (3.85%) | 2.10B (2.53%) | 0.40B (1.60%) | **8.35B** | 3.21% |
| 11 | `cybersec_standards` *(+W6)* | **HQ (Flagship Specialty)** | 8.00B (5.26%) | 4.10B (4.94%) | 1.40B (5.60%) | **13.50B** | 5.19% |
| 12 | **`parallel_bridges`** *(CLKT)* | **Bucket `mixed/` (Front-Load!)** | **7.30B (4.80%)** | 3.40B (4.10%) | 1.00B (4.00%) | **11.70B** | **4.50%** |
| 13 | `unknown` | **Long-Tail/Residual** *(incl. `korpus_bahasa` ≤3.5×)* | 9.20B (6.05%) | 4.00B (4.82%) | 1.00B (4.00%) | **14.20B** | 5.46% |
| | **TOTAL** | — | **152.00B (100%)** | **83.00B (100%)** | **25.00B (100%)** | **260.00B** | **100.00%** |

#### C. Distribusi Token × 13 Domain × 6 Bahasa (`260.00B` Exact — Bebas Distorsi di Semua Domain)

| # | Kode Domain | EN | AR | KO | JA | ZH | ID | **Total Domain** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `edu_textbooks` | 7.11B | 9.59B | 7.34B | 7.02B | 6.50B | 5.19B | **42.75B** |
| 2 | `web_news` | 7.74B | 10.42B | 8.00B | 7.65B | 7.08B | 5.66B | **46.55B** |
| 3 | **`code_docs`** | **14.49B** | **5.33B** | **4.07B** | **3.89B** | **3.61B** | **3.11B** | **34.50B** |
| 4 | **`math_reasoning`** | **10.16B** | **3.74B** | **2.86B** | **2.73B** | **2.53B** | **2.18B** | **24.20B** |
| 5 | **`natural_sciences`** | **3.01B** | **3.21B** | **2.45B** | **2.34B** | **2.17B** | **1.87B** | **15.05B** |
| 6 | **`books_literature`** | **2.68B** | **3.62B** | **2.77B** | **2.65B** | **2.46B** | **1.97B** | **16.15B** |
| 7 | **`social_law_finance`** | **2.00B** | **2.62B** | **2.00B** | **1.91B** | **1.77B** | **1.40B** | **11.70B** |
| 8 | **`medicine_applied`** | **2.10B** | **2.67B** | **2.04B** | **1.95B** | **1.81B** | **1.43B** | **12.00B** |
| 9 | `qa_forum_dialog` | 1.56B | 2.11B | 1.60B | 1.53B | 1.42B | 1.13B | **9.35B** |
| 10 | `humanities_culture` | 1.39B | 1.88B | 1.43B | 1.37B | 1.27B | 1.01B | **8.35B** |
| 11 | `cybersec_standards` | 2.97B | 2.80B | 2.14B | 2.05B | 1.90B | 1.64B | **13.50B** |
| 12 | **`parallel_bridges`** | **3.28B** | **2.24B** | **1.71B** | **1.64B** | **1.52B** | **1.31B** | **11.70B** |
| 13 | `unknown` | 2.36B | 3.19B | 2.44B | 2.33B | 2.16B | 1.72B | **14.20B** |
| | **TOTAL 6 BAHASA** | **60.85B** | **53.42B** | **40.85B** | **39.06B** | **36.20B** | **29.62B** | **260.00B** |

#### D. Rumus Irisan 4D Lengkap (`Token[fase, domain, bahasa]`)
- Untuk setiap kombinasi `(fase f ∈ {p0..p7}, domain d ∈ {1..13}, bahasa l ∈ {EN,AR,KO,JA,ZH,ID})`, target alokasi token terpaparnya mengikuti:
  `Token(f, d, l) = Budget_Fase(f) × Share_Domain(Stage(f), d) × Share_Bahasa_dalam_Domain(Stage(f), d, l)`
- Seluruh 6 bahasa × 13 domain hadir di **semua 8 fase (`4K → 8K → 16K → 32K → 64K → 128K → 16K Anneal → 128K Anneal`)**, dengan campuran anti-forgetting **~50% dokumen panjang asli (`64K–128K+`: buku Wikisource/DOAB + multi-file repo kode `stackv2`) + ~50% pendek/menengah** pada `p4`, `p5`, dan `p7`.


