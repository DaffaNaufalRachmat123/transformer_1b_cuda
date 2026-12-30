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

## Bagian 3 — Strategi Pengumpulan & Penyeimbangan Data Aktual (Plan v3.2 — Implementasi `225b_128k`)

Strategi pengumpulan data aktual pada Disk `D:` dirancang berdasarkan riset LLM multilingual `1B–7B` (**He et al. ACL 2025**, **UniMax ICLR 2023**, **Muennighoff et al. NeurIPS 2023**, **Foroutan et al. 2025/2026**, **EuroLLM-1.7B**, **SmolLM3-3B**, **MiniCPM-2.4B-128K**, dan **OLMo 2 / Dolmino**). Total anggaran dinaikkan dari `220B → 225B` (`225b_128k`) agar **seluruh 12 domain standar industri tetap 100% utuh (`215.60B`, 0 token dikurangi)** dan **domain ke-13 `unknown` (`9.40B`, `4.18%`) ditambahkan di atasnya** secara seimbang lintas 6 bahasa dan 8 fase.

### 3.1 Kebijakan Kebersihan & Provenansi Wajib
- **0% Distilasi LLM & 0% Machine Translation:** Seluruh korpus berasal dari dataset terbuka tulisan manusia asli (`UNGATED`, lisensi terbuka); sumber sintetis/MT (seperti `maywell/korean_textbooks` & `FineWeb-Edu-Arabic-24M`) ditolak 100%.
- **0% Sensor NSFW / Judol / Topik:** Hanya sanitasi struktural **V4 7-layer** (UTF-8 valid tanpa `\ufffd`, 0 tag asing/distilasi, 0 control char, markdown fence ` ``` ` & `$$` tertutup, Bloom deduplikasi 64-bit, dan dekontaminasi holdout `2,368` probe).
- **Strict Per-Document Script/Language Gate:** Setiap dokumen non-EN wajib lolos ambang aksara (`AR ≥35%` Arab, `ZH ≥35%` Han & `<2%` Kana, `KO ≥25%` Hangul, `JA ≥25%` Kana+Han & `≥5%` Kana, `ID` stopword `id > en`) agar tidak ada kebocoran teks EN/bahasa daerah.
- **Anti-Garbage & Anti-Overfit Domain `unknown`:** Domain `unknown` berisi dokumen bersih *long-tail / out-of-taxonomy* (olahraga, kuliner, travel, hobi/DIY, otomotif, musik, game, gaya hidup, catatan lintas-domain) + `D:\korpus_bahasa` (dibatasi ketat **`≤ 3.5×` epoch / `~0.10B` max paparan** agar tidak overfit; sisa **`~9.30B`** berasal dari `~12B–18B` pool *long-tail* unik `≤ 0.75×` epoch, sedangkan stub/boilerplate dibuang di filter V4).
- **Preservasi Long-Context Asli (`64K–128K+`):** `max_bytes = 600_000` pada streaming builder (buku & paper penuh tidak dipotong).

### 3.2 Target Supply Unik 6 Bahasa (Paritas Fertilitas + EN Anchor `22.5%` pada `225b_128k`)

Melalui pemangkasan bedah shard surplus EN & non-6-bahasa (`240` shard, mempertahankan `99.7%` non-EN + `40` shard terstratifikasi `01a` berisi `8.09B` Code & `5.46B` Math + `11.33B` EN `64K–128K+`) serta ekspansi 5 Wave (`corpus_opsi1_103b`, `+98.45B` tok98 / `103.91B` raw65):

| Bahasa | Fertilitas (`vocab_10`) | Supply Awal Dipertahankan | Ekspansi 5 Wave (`tok98` / `raw65`) | **Supply Unik Akhir (`tok98`)** | Budget `225b_128k` | **Implied Epoch** |
|---|---:|---:|---:|---:|---:|---:|
| **EN** | `1.000×` | 49.93B *(incl. 8.09B Code, 5.46B Math, 8.54B Par)* | — | **49.93B** | 50.62B (22.5%) | **1.01×** |
| **AR** | `1.737×` | 14.35B | +28.65B (`29.28B` raw65) | **43.00B** | 46.82B (20.8%) | **1.09×** |
| **KO** | `1.327×` | 14.30B | +18.20B (`18.79B` raw65) | **32.50B** | 35.77B (15.9%) | **1.10×** |
| **JA** | `1.267×` | 13.59B | +17.41B (`18.21B` raw65) | **31.00B** | 34.20B (15.2%) | **1.10×** |
| **ZH** | `1.176×` | 8.82B | +20.18B (`22.40B` raw65) | **29.00B** | 31.70B (14.1%) | **1.09×** |
| **ID** | `1.015×` | 10.98B | +14.02B (`15.23B` raw65) | **25.00B** | 25.89B (11.5%) | **1.04×** |
| **TOTAL** | — | **111.97B** | **+98.45B tok98 (`103.91B` raw65)** | **210.43B** | **225.00B** | **1.07× avg** |

### 3.3 Sumber Pengumpulan 5 Wave (`build_opsi1_103b_13domains.py`)
1. **Wave 1 — AR (`04a_ar_hplt_hq` + `04b_ar_101b_fw2`, `29.28B` raw65):** `HPLT/HPLT2.0_cleaned/ara_Arab_1..5` (`229.97 GiB`, CC0-1.0), `ClusterlabAi/101_billion_arabic_words_dataset` (`offset=180`), `HuggingFaceFW/fineweb-2/arb_Arab` (`offset=18`).
2. **Wave 2 — ZH (`04c_zh_edu_hq` + `04d_zh_hplt_fw2`, `22.40B` raw65):** `opencsg/Fineweb-Edu-Chinese-V2.1/3_4` (`116.37 GiB`), `HPLT/HPLT2.0_cleaned/zho_Hans_1..10`, `HuggingFaceFW/fineweb-2/cmn_Hani` (`offset=60`).
3. **Wave 3 — KO (`04e_ko_edu_hq` + `04f_ko_hplt_fw2`, `18.79B` raw65):** `minpeter/fineweb-2-edu-korean-score-2` (`38.50 GiB`, dengan strict Hangul gate), `HPLT/HPLT2.0_cleaned/kor_Hang` (`113.06 GiB`), `HuggingFaceFW/fineweb-2/kor_Hang` (`offset=16`).
4. **Wave 4 — JA (`04g_ja_edu_books` + `04h_ja_hplt_fw2`, `18.21B` raw65):** `globis-university/aozorabunko-clean` (buku penuh uncut), `hotchpotch/fineweb-2-edu-japanese` (`241.15 GiB`), `HPLT/HPLT2.0_cleaned/jpn_Jpan_1..10`, `HuggingFaceFW/fineweb-2/jpn_Jpan` (`offset=50`).
5. **Wave 5 — ID (`04i_id_hplt_edu` + `04j_id_news_fw2`, `15.23B` raw65):** `cloverx-id/loomy-repository-indonesian-edu-text` (kurikulum, jurnal ilmiah, dokumentasi teknis, kesehatan, berita — dengan strict ID stopword gate), `HPLT/HPLT2.0_cleaned/ind_Latn_1..4` (`212.50 GiB`), `HuggingFaceFW/fineweb-2/ind_Latn` (`offset=18`).
- **Domain #13 (`unknown_other`):** Seluruh `98` file `.jsonl` dari `D:\korpus_bahasa\data\korpus` di-merge & disanitasi V4 (`0` defect) ke `D:\transformer_175b_data\corpus_unknown_other\korpus_bahasa_unknown_other.txt` (`36,500` dokumen unik).

### 3.4 Jadwal 8-Fase `225b_128k` & *3-Stage Domain/Language Shifting* (`train_cuda.cu` + `pretrain_dataset.h/.cpp`)

| Fase | Rentang | `seq_len` | `ROPE_THETA_GLOBAL` | LR (`WSD 1-sqrt`) | Stage Shifting (9-Bucket Non-Overlapping) |
|---|---|---:|---:|---|---|
| `p0 base_4k` | `0B → 133B` (133.0B) | `4,096` | `500,000` | Warmup → Peak | **Stage 0 (Foundation):** `EN 0.157`, `AR 0.170`, `KO 0.130`, `JA 0.124`, `ZH 0.115`, `ID 0.099`, `Code 0.108`, `Math 0.068`, `Mixed 0.029` · `HQ 1.0× / Web 1.0×` |
| `p1..p4` | `133B → 192.5B` (59.5B) | `8K→64K` | `500K→2.5M` | **100% Peak** | **Stage 1 (Mid-Train):** `EN 0.100`, `AR 0.168`, `KO 0.128`, `JA 0.123`, `ZH 0.114`, `ID 0.098`, `Code 0.137`, `Math 0.098`, `Mixed 0.034` · `HQ 1.4× / Web 0.80×` |
| `p5 long_128k` | `192.5B → 204.5B` (12.0B) | `131,072` | **`5,000,000`** | **100% Peak** | **Stage 1 (128K Native):** Adaptasi RoPE `5.0M` selesai pada Peak LR penuh sebelum WSD decay |
| `p6 anneal_16k` | `204.5B → 217B` (12.5B) | `16,384` | **`5,000,000`** | **WSD Decay (`20.5B`)** | **Stage 2 (Annealing):** `EN 0.042`, `AR 0.165`, `KO 0.126`, `JA 0.121`, `ZH 0.112`, `ID 0.097`, `Code 0.176`, `Math 0.127`, `Mixed 0.034` · `HQ 2.2× / Web 0.50×` |
| `p7 anneal_128k` | `217B → 225B` (8.0B) | `131,072` | **`5,000,000`** | **WSD Decay → 0** | **Stage 2 (Final 128K Polish):** ~50% buku/code/paper `64K–128K+` + ~50% HQ pendek/menengah |

### 3.5 Matriks Target 4D (`Token × 6 Bahasa × 13 Domain × 8 Fase Context Size 4K–128K` = `225.00B` Exact)

#### A. Distribusi Token × 6 Bahasa × 8 Fase Context Size (`225.00B` Total)

| Fase (`seq_len`, Stage) | EN | AR | KO | JA | ZH | ID | **Total Fase** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p0 base_4k` (`4K`, Stage 0) | 31.92B | 27.13B | 20.75B | 19.82B | 18.35B | 15.03B | **133.00B** |
| `p1 mid_8k` (`8K`, Stage 1) | 4.83B | 4.88B | 3.73B | 3.56B | 3.31B | 2.69B | **23.00B** |
| `p2 long_16k` (`16K`, Stage 1) | 3.04B | 3.07B | 2.35B | 2.25B | 2.09B | 1.70B | **14.50B** |
| `p3 long_32k` (`32K`, Stage 1) | 2.52B | 2.55B | 1.94B | 1.86B | 1.73B | 1.40B | **12.00B** |
| `p4 long_64k` (`64K`, Stage 1) | 2.10B | 2.12B | 1.62B | 1.55B | 1.44B | 1.17B | **10.00B** |
| `p5 long_128k` (`128K`, Stage 1 Peak LR) | 2.52B | 2.55B | 1.94B | 1.86B | 1.73B | 1.40B | **12.00B** |
| `p6 anneal_16k` (`16K`, Stage 2 Decay) | 2.25B | 2.76B | 2.10B | 2.01B | 1.86B | 1.52B | **12.50B** |
| `p7 anneal_128k` (`128K`, Stage 2 Decay) | 1.44B | 1.76B | 1.34B | 1.29B | 1.19B | 0.98B | **8.00B** |
| **TOTAL 225B (Pangsa)** | **50.62B (22.5%)** | **46.82B (20.8%)** | **35.77B (15.9%)** | **34.20B (15.2%)** | **31.70B (14.1%)** | **25.89B (11.5%)** | **225.00B (100%)** |

#### B. Distribusi Token × 13 Domain × 3 Stage Shifting (`12 Domain 100% Utuh = 215.60B` + `unknown = 9.40B`)

| # | Kode Domain | Kelompok Loader | Stage 0 (`p0: 4K`, `133.0B`) | Stage 1 (`p1..p5: 8K–128K`, `71.5B`) | Stage 2 (`p6..p7: Anneal`, `20.5B`) | **Total 225B** | Pangsa (%) |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `edu_textbooks` | **HQ** | 23.40B (17.59%) | 14.35B (20.07%) | 5.00B (24.39%) | **42.75B** | 19.00% |
| 2 | `web_news` | **Web** | 31.20B (23.46%) | 12.95B (18.11%) | 2.40B (11.71%) | **46.55B** | 20.69% |
| 3 | `code_docs` | **Bucket `code/`** | 14.30B (10.75%) | 9.80B (13.71%) | 3.60B (17.56%) | **27.70B** | 12.31% |
| 4 | `math_reasoning` | **Bucket `math/`** | 9.10B (6.84%) | 7.00B (9.79%) | 2.60B (12.68%) | **18.70B** | 8.31% |
| 5 | `natural_sciences` | **HQ** | 7.80B (5.86%) | 4.90B (6.85%) | 1.60B (7.80%) | **14.30B** | 6.36% |
| 6 | `books_literature` | **HQ** | 8.45B (6.35%) | 4.90B (6.85%) | 1.30B (6.34%) | **14.65B** | 6.51% |
| 7 | `social_law_finance` | **HQ** | 7.15B (5.38%) | 3.50B (4.90%) | 0.80B (3.90%) | **11.45B** | 5.09% |
| 8 | `medicine_applied` | **HQ** | 7.15B (5.38%) | 3.50B (4.90%) | 0.80B (3.90%) | **11.45B** | 5.09% |
| 9 | `qa_forum_dialog` | **Web** | 6.50B (4.89%) | 2.45B (3.43%) | 0.40B (1.95%) | **9.35B** | 4.16% |
| 10 | `humanities_culture` | **HQ** | 5.85B (4.40%) | 2.10B (2.94%) | 0.40B (1.95%) | **8.35B** | 3.71% |
| 11 | `cybersec_standards` | **HQ** | 1.95B (1.47%) | 1.05B (1.47%) | 0.30B (1.46%) | **3.30B** | 1.47% |
| 12 | `parallel_bridges` | **Bucket `mixed/`** | 3.90B (2.93%) | 2.45B (3.43%) | 0.70B (3.41%) | **7.05B** | 3.13% |
| 13 | **`unknown`** | **Long-Tail/Residual** *(incl. `korpus_bahasa` ≤3.5×)* | **6.25B (4.70%)** | **2.55B (3.57%)** | **0.60B (2.93%)** | **9.40B** | **4.18%** |
| | **TOTAL** | — | **133.00B (100%)** | **71.50B (100%)** | **20.50B (100%)** | **225.00B** | **100.00%** |

#### C. Distribusi Token × 13 Domain × 6 Bahasa (`225.00B` Exact — Bebas Distorsi di Semua Domain)

| # | Kode Domain | EN | AR | KO | JA | ZH | ID | **Total Domain** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `edu_textbooks` | 7.07B | 9.61B | 7.34B | 7.02B | 6.50B | 5.21B | **42.75B** |
| 2 | `web_news` | 7.71B | 10.46B | 7.99B | 7.64B | 7.09B | 5.66B | **46.55B** |
| 3 | `code_docs` | 11.63B | 4.28B | 3.27B | 3.12B | 2.90B | 2.50B | **27.70B** |
| 4 | `math_reasoning` | 7.85B | 2.88B | 2.21B | 2.11B | 1.96B | 1.69B | **18.70B** |
| 5 | `natural_sciences` | 2.86B | 3.05B | 2.33B | 2.22B | 2.06B | 1.78B | **14.30B** |
| 6 | `books_literature` | 2.42B | 3.29B | 2.51B | 2.41B | 2.23B | 1.79B | **14.65B** |
| 7 | `social_law_finance` | 1.89B | 2.57B | 1.97B | 1.88B | 1.74B | 1.40B | **11.45B** |
| 8 | `medicine_applied` | 1.89B | 2.57B | 1.97B | 1.88B | 1.74B | 1.40B | **11.45B** |
| 9 | `qa_forum_dialog` | 1.55B | 2.10B | 1.60B | 1.54B | 1.42B | 1.14B | **9.35B** |
| 10 | `humanities_culture` | 1.38B | 1.88B | 1.43B | 1.37B | 1.27B | 1.02B | **8.35B** |
| 11 | `cybersec_standards` | 0.55B | 0.74B | 0.57B | 0.54B | 0.50B | 0.40B | **3.30B** |
| 12 | `parallel_bridges` | 2.26B | 1.28B | 0.97B | 0.93B | 0.86B | 0.75B | **7.05B** |
| 13 | **`unknown`** | **1.56B** | **2.11B** | **1.61B** | **1.54B** | **1.43B** | **1.15B** | **9.40B** |
| | **TOTAL 6 BAHASA** | **50.62B** | **46.82B** | **35.77B** | **34.20B** | **31.70B** | **25.89B** | **225.00B** |

#### D. Rincian Domain #13 `unknown` (`9.40B`) × 8 Fase Context Size × 6 Bahasa

| Fase (`seq_len`, Stage) | Share `unknown` | EN | AR | KO | JA | ZH | ID | **Total `unknown`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `p0 base_4k` (`4K`, Stage 0) | **4.70%** | 1.03B | 1.40B | 1.07B | 1.03B | 0.95B | 0.76B | **6.25B** |
| `p1 mid_8k` (`8K`, Stage 1) | **3.57%** | 0.14B | 0.18B | 0.14B | 0.14B | 0.13B | 0.10B | **0.82B** |
| `p2 long_16k` (`16K`, Stage 1) | **3.57%** | 0.09B | 0.12B | 0.09B | 0.09B | 0.08B | 0.06B | **0.52B** |
| `p3 long_32k` (`32K`, Stage 1) | **3.57%** | 0.07B | 0.10B | 0.07B | 0.07B | 0.07B | 0.05B | **0.43B** |
| `p4 long_64k` (`64K`, Stage 1) | **3.57%** | 0.06B | 0.08B | 0.06B | 0.06B | 0.05B | 0.04B | **0.36B** |
| `p5 long_128k` (`128K`, Stage 1) | **3.57%** | 0.07B | 0.10B | 0.07B | 0.07B | 0.07B | 0.05B | **0.43B** |
| `p6 anneal_16k` (`16K`, Stage 2) | **2.93%** | 0.06B | 0.08B | 0.06B | 0.06B | 0.06B | 0.05B | **0.37B** |
| `p7 anneal_128k` (`128K`, Stage 2) | **2.93%** | 0.04B | 0.05B | 0.04B | 0.04B | 0.04B | 0.03B | **0.23B** |
| **TOTAL `unknown` (4.18%)** | — | **1.56B** | **2.11B** | **1.61B** | **1.54B** | **1.43B** | **1.15B** | **9.40B** |

#### E. Rumus Irisan 4D Lengkap (`Token[fase, domain, bahasa]`)
- Untuk setiap kombinasi `(fase f ∈ {p0..p7}, domain d ∈ {1..13}, bahasa l ∈ {EN,AR,KO,JA,ZH,ID})`, target alokasi token terpaparnya mengikuti:
  `Token(f, d, l) = Budget_Fase(f) × Share_Domain(Stage(f), d) × Share_Bahasa_dalam_Domain(Stage(f), d, l)`
- Seluruh 6 bahasa × 13 domain hadir di **semua 8 fase (`4K → 8K → 16K → 32K → 64K → 128K → 16K Anneal → 128K Anneal`)**, dengan campuran anti-forgetting **~50% dokumen panjang asli (`64K–128K+`) + ~50% pendek/menengah** pada `p4`, `p5`, dan `p7`.


