# 5D Plan — Cross-Lingual Knowledge Transfer

Target kedua rencana: model 1.37B dapat menjawab pertanyaan dalam EN, JA, ID, KO, ZH, atau AR tentang fakta yang dipelajari hanya dalam salah satu bahasa lain. Contoh: fakta fiksi ilmiah hanya muncul dalam EN saat pretraining, lalu model menjawab dalam JA tanpa dokumen sumber di prompt. Ini berbeda dari menerjemahkan konteks yang diberikan saat inferensi.

Pilih **satu** anggaran total, bukan 180B + 220B. B = miliar token non-padding yang diproses, termasuk paparan ulang. Semua kuota adalah usulan eksperimen tanpa distilasi dari LLM teacher. Lihat [audit dan panduan implementasi](CROSS_LINGUAL.md).

### Lima dimensi yang berlaku untuk kedua rencana

| Dimensi | Kebijakan |
|---|---|
| Token | Hitung token aktual setelah tokenisasi, deduplikasi, packing dan masking. Laporkan token unik, token terpapar dan token target loss secara terpisah. |
| Bahasa | Jaga paritas kapasitas semantik 6 bahasa (`EN, ID, ZH, JA, KO, AR`) berdasarkan fertilitas terukur `vocab_10` (`AR 1.737× > KO 1.327× > JA 1.267× > ZH 1.176× > ID 1.015× ≥ EN 1.000×`) dengan EN anchor `24% → 21% → 18%` (rata-rata `22.5%`) dan seluruh 6 bahasa dijaga pada `0.99×–1.08×` epoch unik. Tandai kode netral dan teks multibahasa secara terpisah. |
| Domain | Gunakan taksonomi **13 domain resmi (12 Domain Standar Industri + `unknown_other`)**: `edu_textbooks`, `web_news`, `code_docs`, `math_reasoning`, `natural_sciences`, `books_literature`, `social_law_finance`, `medicine_applied`, `qa_forum_dialog`, `humanities_culture`, `cybersec_standards`, `parallel_bridges`, dan `unknown_other` (termasuk merge `D:\korpus_bahasa`). Terapkan *3-Stage Domain Shifting* (`HQ` naik bertahap saat mid-training & WSD annealing; `web_news` dijaga `≥ 12%` anti-forgetting). |
| Context | Naikkan batas `4K → 8K → 16K → 32K → 64K → 128K` secara bertahap pada **100% Peak LR** (`p0..p5`, adaptasi penuh `theta=5.0M` selesai SEBELUM decay), diikuti **20B WSD Decay Annealing** (`p6 anneal_16k` + `p7 anneal_128k` dengan `theta=5.0M` konstan). Pertahankan campuran anti-forgetting ~50% dokumen panjang asli (`64K–128K+` uncut) + ~50% dokumen pendek/menengah. |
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

## Bagian 3 — Strategi Pengumpulan & Penyeimbangan Data Aktual (Plan v3.3 — Implementasi `235b_128k`)

Strategi pengumpulan data aktual pada Disk `D:` dirancang berdasarkan riset LLM multilingual `1B–7B` (**He et al. ACL 2025**, **UniMax ICLR 2023**, **Muennighoff et al. NeurIPS 2023**, **Foroutan et al. 2025/2026**, **EuroLLM-1.7B**, **SmolLM3-3B**, **MiniCPM-2.4B-128K**, dan **OLMo 2 / Dolmino**). Total anggaran dinaikkan bersih ke **`235.00B` (`235b_128k`)** agar **seluruh 11 domain industri lainnya tetap 100% utuh (`212.30B`, 0 token dikurangi)** sambil menaikkan **`cybersec_standards` (`3.30B → 8.50B`, `3.62%`)** dan **`unknown` (`9.40B → 14.20B`, `6.04%`)** agar proporsional lintas seluruh 13 domain × 6 bahasa × 8 fase.

### 3.1 Kebijakan Kebersihan & Provenansi Wajib
- **0% Distilasi LLM & 0% Machine Translation:** Seluruh korpus berasal dari dataset terbuka tulisan manusia asli (`UNGATED`, lisensi terbuka); sumber sintetis/MT (seperti `maywell/korean_textbooks` & `FineWeb-Edu-Arabic-24M`) ditolak 100%.
- **0% Sensor NSFW / Judol / Topik:** Hanya sanitasi struktural **V4 7-layer** (UTF-8 valid tanpa `\ufffd`, 0 tag asing/distilasi, 0 control char, markdown fence ` ``` ` & `$$` tertutup, Bloom deduplikasi 64-bit, dan dekontaminasi holdout `2,368` probe).
- **Strict Per-Document Script/Language Gate:** Setiap dokumen non-EN wajib lolos ambang aksara (`AR ≥35%` Arab, `ZH ≥35%` Han & `<2%` Kana, `KO ≥25%` Hangul, `JA ≥25%` Kana+Han & `≥5%` Kana, `ID` stopword `id > en`) agar tidak ada kebocoran teks EN/bahasa daerah.
- **Anti-Overfit Domain `cybersec_standards` (`8.50B`):** Karena target `cybersec_standards` naik menjadi `8.50B`, ditambahkan **Wave 6 khusus (`04k_cybersec_6lang_hq`, `+1.80B` unik / `~1.5 GiB` Zstd-15)** berisi RFC/arXiv-`cs.CR`/NVD-CVE/OWASP & artikel keamanan siber 6 bahasa dari `HPLT2.0`/`FineWeb-2`, sehingga supply unik `cybersec` mencapai **`~3.0B–3.5B`** (`≤ 2.8×` epoch, aman di bawah ambang `4.0×` Muennighoff 2023).
- **Anti-Garbage & Anti-Overfit Domain `unknown` (`14.20B`):** Domain `unknown` berisi dokumen bersih *long-tail / out-of-taxonomy* (olahraga, kuliner, travel, hobi/DIY, otomotif, musik, game, gaya hidup, catatan lintas-domain; `~17B–25B` pool unik → `≤ 0.8×` epoch) + `D:\korpus_bahasa` (dibatasi ketat **`≤ 3.5×` epoch / `~0.10B` max paparan**; stub/boilerplate dibuang di filter V4).
- **Preservasi Long-Context Asli (`64K–128K+`):** `max_bytes = 600_000` pada streaming builder (buku & paper penuh tidak dipotong).

### 3.2 Target Supply Unik 6 Bahasa (Paritas Fertilitas + EN Anchor `22.5%` pada `235b_128k`)

Melalui pemangkasan bedah shard surplus EN & non-6-bahasa (`240` shard, mempertahankan `99.7%` non-EN + `40` shard terstratifikasi `01a` berisi `8.09B` Code & `5.46B` Math + `11.33B` EN `64K–128K+`) serta ekspansi 5 Wave + Wave 6 Cybersec (`corpus_opsi1_103b`, `+100.25B` tok98):

| Bahasa | Fertilitas (`vocab_10`) | Supply Awal Dipertahankan | Ekspansi Wave 1–6 (`tok98`) | **Supply Unik Akhir (`tok98`)** | Budget `235b_128k` | **Implied Epoch** |
|---|---:|---:|---:|---:|---:|---:|
| **EN** | `1.000×` | 49.93B *(incl. 8.09B Code, 5.46B Math, 8.54B Par)* | +0.30B *(Wave 6 Cyber)* | **50.23B** | 52.88B (22.5%) | **1.05×** |
| **AR** | `1.737×` | 14.35B | +29.00B *(W1 + W6)* | **43.35B** | 48.85B (20.8%) | **1.13×** |
| **KO** | `1.327×` | 14.30B | +18.50B *(W3 + W6)* | **32.80B** | 37.36B (15.9%) | **1.14×** |
| **JA** | `1.267×` | 13.59B | +17.71B *(W4 + W6)* | **31.30B** | 35.73B (15.2%) | **1.14×** |
| **ZH** | `1.176×` | 8.82B | +20.48B *(W2 + W6)* | **29.30B** | 33.12B (14.1%) | **1.13×** |
| **ID** | `1.015×` | 10.98B | +14.27B *(W5 + W6)* | **25.25B** | 27.06B (11.5%) | **1.07×** |
| **TOTAL** | — | **111.97B** | **+100.25B tok98** | **212.23B** | **235.00B** | **1.11× avg (SEMUA ≤ 1.14×!)** |

### 3.3 Sumber Pengumpulan 5 Wave (`build_opsi1_103b_13domains.py`)
1. **Wave 1 — AR (`04a_ar_hplt_hq` + `04b_ar_101b_fw2`, `29.28B` raw65):** `HPLT/HPLT2.0_cleaned/ara_Arab_1..5` (`229.97 GiB`, CC0-1.0), `ClusterlabAi/101_billion_arabic_words_dataset` (`offset=180`), `HuggingFaceFW/fineweb-2/arb_Arab` (`offset=18`).
2. **Wave 2 — ZH (`04c_zh_edu_hq` + `04d_zh_hplt_fw2`, `22.40B` raw65):** `opencsg/Fineweb-Edu-Chinese-V2.1/3_4` (`116.37 GiB`), `HPLT/HPLT2.0_cleaned/zho_Hans_1..10`, `HuggingFaceFW/fineweb-2/cmn_Hani` (`offset=60`).
3. **Wave 3 — KO (`04e_ko_edu_hq` + `04f_ko_hplt_fw2`, `18.79B` raw65):** `minpeter/fineweb-2-edu-korean-score-2` (`38.50 GiB`, dengan strict Hangul gate), `HPLT/HPLT2.0_cleaned/kor_Hang` (`113.06 GiB`), `HuggingFaceFW/fineweb-2/kor_Hang` (`offset=16`).
4. **Wave 4 — JA (`04g_ja_edu_books` + `04h_ja_hplt_fw2`, `18.21B` raw65):** `globis-university/aozorabunko-clean` (buku penuh uncut), `hotchpotch/fineweb-2-edu-japanese` (`241.15 GiB`), `HPLT/HPLT2.0_cleaned/jpn_Jpan_1..10`, `HuggingFaceFW/fineweb-2/jpn_Jpan` (`offset=50`).
5. **Wave 5 — ID (`04i_id_hplt_edu` + `04j_id_news_fw2`, `15.23B` raw65):** `cloverx-id/loomy-repository-indonesian-edu-text` (kurikulum, jurnal ilmiah, dokumentasi teknis, kesehatan, berita — dengan strict ID stopword gate), `HPLT/HPLT2.0_cleaned/ind_Latn_1..4` (`212.50 GiB`), `HuggingFaceFW/fineweb-2/ind_Latn` (`offset=18`).
6. **Wave 6 — Cybersec 6-Bahasa (`04k_cybersec_6lang_hq`, `+1.80B` tok98 / `~1.5 GiB`):** Ekstraksi terarah keamanan siber 6 bahasa (`arXiv cs.CR`, IETF RFC, NVD/CVE/OWASP/CWE, dokumentasi keamanan Linux/TLS/kriptografi, dan artikel cybersec terfilter dari `HPLT2.0`/`FineWeb-2` lintas `EN, AR, KO, JA, ZH, ID`) agar target `8.50B` `cybersec_standards` berjalan di **`≤ 2.8×` epoch** (0% overfitting!).
- **Domain #13 (`unknown`):** Seluruh `98` file `.jsonl` dari `D:\korpus_bahasa\data\korpus` di-merge & disanitasi V4 (`0` defect) ke `D:\transformer_175b_data\corpus_unknown_other\korpus_bahasa_unknown_other.txt` (`36,500` dokumen unik, dibatasi `≤ 3.5×` epoch), digabung dengan dokumen *long-tail* bersih dari pool 6 bahasa.

### 3.4 Jadwal 8-Fase `235b_128k` & *3-Stage Domain/Language Shifting* (`train_cuda.cu` + `pretrain_dataset.h/.cpp`)

| Fase | Rentang | `seq_len` | `ROPE_THETA_GLOBAL` | LR (`WSD 1-sqrt`) | Stage Shifting (9-Bucket Non-Overlapping) |
|---|---|---:|---:|---|---|
| `p0 base_4k` | `0B → 139B` (139.0B) | `4,096` | `500,000` | Warmup → Peak | **Stage 0 (Foundation):** `EN 0.160`, `AR 0.172`, `KO 0.131`, `JA 0.125`, `ZH 0.116`, `ID 0.100`, `Code 0.103`, `Math 0.065`, `Mixed 0.028` · `HQ 1.0× / Web 1.0×` |
| `p1..p4` | `139B → 201.5B` (62.5B) | `8K→64K` | `500K→2.5M` | **100% Peak** | **Stage 1 (Mid-Train):** `EN 0.105`, `AR 0.169`, `KO 0.129`, `JA 0.124`, `ZH 0.115`, `ID 0.099`, `Code 0.132`, `Math 0.094`, `Mixed 0.033` · `HQ 1.4× / Web 0.80×` |
| `p5 long_128k` | `201.5B → 213.5B` (12.0B) | `131,072` | **`5,000,000`** | **100% Peak** | **Stage 1 (128K Native):** Adaptasi RoPE `5.0M` selesai pada Peak LR penuh sebelum WSD decay |
| `p6 anneal_16k` | `213.5B → 226.5B` (13.0B) | `16,384` | **`5,000,000`** | **WSD Decay (`21.5B`)** | **Stage 2 (Annealing):** `EN 0.048`, `AR 0.168`, `KO 0.128`, `JA 0.123`, `ZH 0.114`, `ID 0.098`, `Code 0.167`, `Math 0.121`, `Mixed 0.033` · `HQ 2.2× / Web 0.50×` |
| `p7 anneal_128k` | `226.5B → 235B` (8.5B) | `131,072` | **`5,000,000`** | **WSD Decay → 0** | **Stage 2 (Final 128K Polish):** ~50% buku/code/paper `64K–128K+` + ~50% HQ pendek/menengah |

### 3.5 Matriks Target 4D (`Token × 6 Bahasa × 13 Domain × 8 Fase Context Size 4K–128K` = `235.00B` Exact)

#### A. Distribusi Token × 6 Bahasa × 8 Fase Context Size (`235.00B` Total)

| Fase (`seq_len`, Stage) | EN | AR | KO | JA | ZH | ID | **Total Fase** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p0 base_4k` (`4K`, Stage 0) | 33.36B | 28.36B | 21.68B | 20.71B | 19.18B | 15.71B | **139.00B** |
| `p1 mid_8k` (`8K`, Stage 1) | 5.04B | 5.08B | 3.89B | 3.72B | 3.46B | 2.81B | **24.00B** |
| `p2 long_16k` (`16K`, Stage 1) | 3.15B | 3.17B | 2.43B | 2.33B | 2.16B | 1.76B | **15.00B** |
| `p3 long_32k` (`32K`, Stage 1) | 2.73B | 2.75B | 2.11B | 2.02B | 1.87B | 1.52B | **13.00B** |
| `p4 long_64k` (`64K`, Stage 1) | 2.21B | 2.22B | 1.70B | 1.63B | 1.51B | 1.23B | **10.50B** |
| `p5 long_128k` (`128K`, Stage 1 Peak LR) | 2.52B | 2.55B | 1.94B | 1.86B | 1.73B | 1.40B | **12.00B** |
| `p6 anneal_16k` (`16K`, Stage 2 Decay) | 2.34B | 2.86B | 2.18B | 2.09B | 1.94B | 1.59B | **13.00B** |
| `p7 anneal_128k` (`128K`, Stage 2 Decay) | 1.53B | 1.86B | 1.43B | 1.37B | 1.27B | 1.04B | **8.50B** |
| **TOTAL 235B (Pangsa)** | **52.88B (22.5%)** | **48.85B (20.8%)** | **37.36B (15.9%)** | **35.73B (15.2%)** | **33.12B (14.1%)** | **27.06B (11.5%)** | **235.00B (100%)** |

#### B. Distribusi Token × 13 Domain × 3 Stage Shifting (`11 Domain Utuh = 212.30B` + `cybersec = 8.50B` + `unknown = 14.20B`)

| # | Kode Domain | Kelompok Loader | Stage 0 (`p0: 4K`, `139.0B`) | Stage 1 (`p1..p5: 8K–128K`, `74.5B`) | Stage 2 (`p6..p7: Anneal`, `21.5B`) | **Total 235B** | Pangsa (%) |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `edu_textbooks` | **HQ** | 23.40B (16.83%) | 14.35B (19.26%) | 5.00B (23.26%) | **42.75B** | 18.19% |
| 2 | `web_news` | **Web** | 31.20B (22.45%) | 12.95B (17.38%) | 2.40B (11.16%) | **46.55B** | 19.81% |
| 3 | `code_docs` | **Bucket `code/`** | 14.30B (10.29%) | 9.80B (13.15%) | 3.60B (16.74%) | **27.70B** | 11.79% |
| 4 | `math_reasoning` | **Bucket `math/`** | 9.10B (6.55%) | 7.00B (9.40%) | 2.60B (12.09%) | **18.70B** | 7.96% |
| 5 | `natural_sciences` | **HQ** | 7.80B (5.61%) | 4.90B (6.58%) | 1.60B (7.44%) | **14.30B** | 6.09% |
| 6 | `books_literature` | **HQ** | 8.45B (6.08%) | 4.90B (6.58%) | 1.30B (6.05%) | **14.65B** | 6.23% |
| 7 | `social_law_finance` | **HQ** | 7.15B (5.14%) | 3.50B (4.70%) | 0.80B (3.72%) | **11.45B** | 4.87% |
| 8 | `medicine_applied` | **HQ** | 7.15B (5.14%) | 3.50B (4.70%) | 0.80B (3.72%) | **11.45B** | 4.87% |
| 9 | `qa_forum_dialog` | **Web** | 6.50B (4.68%) | 2.45B (3.29%) | 0.40B (1.86%) | **9.35B** | 3.98% |
| 10 | `humanities_culture` | **HQ** | 5.85B (4.21%) | 2.10B (2.82%) | 0.40B (1.86%) | **8.35B** | 3.55% |
| 11 | **`cybersec_standards`** | **HQ (Specialty)** *(+Wave 6)* | **5.00B (3.60%)** | **2.60B (3.49%)** | **0.90B (4.19%)** | **8.50B** | **3.62%** |
| 12 | `parallel_bridges` | **Bucket `mixed/`** | 3.90B (2.81%) | 2.45B (3.29%) | 0.70B (3.26%) | **7.05B** | 3.00% |
| 13 | **`unknown`** | **Long-Tail/Residual** *(incl. `korpus_bahasa` ≤3.5×)* | **9.20B (6.62%)** | **4.00B (5.37%)** | **1.00B (4.65%)** | **14.20B** | **6.04%** |
| | **TOTAL** | — | **139.00B (100%)** | **74.50B (100%)** | **21.50B (100%)** | **235.00B** | **100.00%** |

#### C. Distribusi Token × 13 Domain × 6 Bahasa (`235.00B` Exact — Bebas Distorsi di Semua Domain)

| # | Kode Domain | EN | AR | KO | JA | ZH | ID | **Total Domain** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `edu_textbooks` | 7.11B | 9.59B | 7.33B | 7.02B | 6.50B | 5.20B | **42.75B** |
| 2 | `web_news` | 7.75B | 10.41B | 8.00B | 7.65B | 7.08B | 5.66B | **46.55B** |
| 3 | `code_docs` | 11.63B | 4.28B | 3.27B | 3.12B | 2.90B | 2.50B | **27.70B** |
| 4 | `math_reasoning` | 7.85B | 2.88B | 2.21B | 2.11B | 1.96B | 1.69B | **18.70B** |
| 5 | `natural_sciences` | 2.86B | 3.05B | 2.33B | 2.22B | 2.06B | 1.78B | **14.30B** |
| 6 | `books_literature` | 2.44B | 3.29B | 2.51B | 2.40B | 2.23B | 1.78B | **14.65B** |
| 7 | `social_law_finance` | 1.90B | 2.58B | 1.96B | 1.88B | 1.74B | 1.39B | **11.45B** |
| 8 | `medicine_applied` | 1.90B | 2.58B | 1.96B | 1.88B | 1.74B | 1.39B | **11.45B** |
| 9 | `qa_forum_dialog` | 1.56B | 2.10B | 1.60B | 1.53B | 1.42B | 1.14B | **9.35B** |
| 10 | `humanities_culture` | 1.39B | 1.87B | 1.43B | 1.37B | 1.27B | 1.02B | **8.35B** |
| 11 | **`cybersec_standards`** | **1.87B** | **1.76B** | **1.35B** | **1.29B** | **1.20B** | **1.03B** | **8.50B** |
| 12 | `parallel_bridges` | 2.26B | 1.28B | 0.97B | 0.93B | 0.86B | 0.75B | **7.05B** |
| 13 | **`unknown`** | **2.36B** | **3.18B** | **2.44B** | **2.33B** | **2.16B** | **1.73B** | **14.20B** |
| | **TOTAL 6 BAHASA** | **52.88B** | **48.85B** | **37.36B** | **35.73B** | **33.12B** | **27.06B** | **235.00B** |

#### D. Rincian Domain #11 `cybersec_standards` (`8.50B`) & Domain #13 `unknown` (`14.20B`) × 8 Fase × 6 Bahasa

| Fase (`seq_len`, Stage) | `cybersec` Total (Share) | `cybersec` (EN/AR/KO/JA/ZH/ID) | `unknown` Total (Share) | `unknown` (EN/AR/KO/JA/ZH/ID) |
|---|---:|---|---:|---|
| `p0 base_4k` (`4K`, S0) | **5.00B** (`3.60%`) | `1.10 / 1.04 / 0.79 / 0.76 / 0.71 / 0.61` | **9.20B** (`6.62%`) | `1.53 / 2.06 / 1.58 / 1.51 / 1.40 / 1.12` |
| `p1 mid_8k` (`8K`, S1) | **0.84B** (`3.49%`) | `0.18 / 0.17 / 0.13 / 0.13 / 0.12 / 0.10` | **1.29B** (`5.37%`) | `0.21 / 0.29 / 0.22 / 0.21 / 0.20 / 0.16` |
| `p2 long_16k` (`16K`, S1) | **0.52B** (`3.49%`) | `0.12 / 0.11 / 0.08 / 0.08 / 0.07 / 0.06` | **0.81B** (`5.37%`) | `0.13 / 0.18 / 0.14 / 0.13 / 0.12 / 0.10` |
| `p3 long_32k` (`32K`, S1) | **0.45B** (`3.49%`) | `0.10 / 0.09 / 0.07 / 0.07 / 0.06 / 0.05` | **0.70B** (`5.37%`) | `0.12 / 0.16 / 0.12 / 0.11 / 0.11 / 0.09` |
| `p4 long_64k` (`64K`, S1) | **0.37B** (`3.49%`) | `0.08 / 0.08 / 0.06 / 0.06 / 0.05 / 0.04` | **0.56B** (`5.37%`) | `0.09 / 0.13 / 0.10 / 0.09 / 0.09 / 0.07` |
| `p5 long_128k` (`128K`, S1) | **0.42B** (`3.49%`) | `0.09 / 0.09 / 0.07 / 0.06 / 0.06 / 0.05` | **0.64B** (`5.37%`) | `0.11 / 0.14 / 0.11 / 0.11 / 0.10 / 0.08` |
| `p6 anneal_16k` (`16K`, S2) | **0.54B** (`4.19%`) | `0.12 / 0.11 / 0.09 / 0.08 / 0.08 / 0.07` | **0.60B** (`4.65%`) | `0.10 / 0.14 / 0.10 / 0.10 / 0.09 / 0.07` |
| `p7 anneal_128k` (`128K`, S2) | **0.36B** (`4.19%`) | `0.08 / 0.07 / 0.06 / 0.05 / 0.05 / 0.04` | **0.40B** (`4.65%`) | `0.07 / 0.09 / 0.07 / 0.06 / 0.06 / 0.05` |
| **TOTAL** | **8.50B (`3.62%`)** | **`1.87 / 1.76 / 1.35 / 1.29 / 1.20 / 1.03`** | **14.20B (`6.04%`)** | **`2.36 / 3.18 / 2.44 / 2.33 / 2.16 / 1.73`** |

#### E. Rumus Irisan 4D Lengkap (`Token[fase, domain, bahasa]`)
- Untuk setiap kombinasi `(fase f ∈ {p0..p7}, domain d ∈ {1..13}, bahasa l ∈ {EN,AR,KO,JA,ZH,ID})`, target alokasi token terpaparnya mengikuti:
  `Token(f, d, l) = Budget_Fase(f) × Share_Domain(Stage(f), d) × Share_Bahasa_dalam_Domain(Stage(f), d, l)`
- Seluruh 6 bahasa × 13 domain hadir di **semua 8 fase (`4K → 8K → 16K → 32K → 64K → 128K → 16K Anneal → 128K Anneal`)**, dengan campuran anti-forgetting **~50% dokumen panjang asli (`64K–128K+`) + ~50% pendek/menengah** pada `p4`, `p5`, dan `p7`.


