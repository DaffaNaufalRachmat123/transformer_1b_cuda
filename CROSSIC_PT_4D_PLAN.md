# CrossIC-PT 4D/5D Plan — Zero-Synthetic-Translation Cross-Lingual Knowledge Transfer

Dokumen ini melengkapi [5D_PLAN.md](5D_PLAN.md) dan [CROSS_LINGUAL.md](CROSS_LINGUAL.md) dengan strategi **Cross-Lingual In-Context Pretraining (CrossIC-PT, Wu et al., EMNLP 2025)** yang disesuaikan secara spesifik untuk arsitektur **`config_1b_128k.json`** (`1.37B`, `26` layer, `SWA=2048` + `Global Attn` tiap 4 layer, `dual RoPE 4K–128K`, `vocab_10=98,304`, `weight_tying=true`).

---

## 1. Prinsip Utama (0% Terjemahan Sintetis, 0% `<|translate|>`)

- **Masalah yang dijawab:** Jika bahasa kaya-resource (mis. `EN` 10B token) memiliki pengetahuan yang **tidak ada** di bahasa target (mis. `ID` 5B token), kita **tidak** menerjemahkan 5B fakta tersebut secara sintetis.
- **Mekanisme CrossIC-PT:** Kita mengambil **dokumen asli tulisan manusia** yang membahas topik sama antar-bahasa (Wikipedia QID, MDN Web Docs, OWASP/ProGit, WikiMatrix/TED comparable) lalu **menyelang-nyelingkan potongan semantik (`256–512` token)** di dalam satu context window.
- **Mengapa SWA-Aware Chunking wajib di `config_1b_128k.json`:**
  3 dari 4 layer Transformer memakai Sliding Window Attention (`swa_window = 2048`). Menaruh artikel penuh 3.000 token EN diikuti 3.000 token ID membuat 75% layer tidak bisa saling memperhatikan antar-bahasa. Dengan `render_crossic_pt_chunks()` di `llm_data_pipeline/mixing/crosslingual.py`, jarak antar-chunk lintas bahasa selalu `< 1.024` token (`<= swa_window / 2`), sehingga **100% dari 26 layer** berpartisipasi dalam alignment *shared weights*.
- **Mengapa tidak menggunakan *Contrastive Loss* / *Alignment Loss* eksplisit di Tahap 4:**
  Trainer CUDA kita ([transformer/train_cuda.cu](transformer/train_cuda.cu)) sengaja memakai **murni CLM (`Cross-Entropy`) + `z_loss`** pada blok CrossIC-PT. Menambahkan *Contrastive/InfoNCE Loss* memaksa kebutuhan pasangan terjemahan paralel sejajar, memangkas throughput GPU ~40–60%, membengkakkan VRAM, dan rawan merusak kualitas generatif CLM. Penyelarasan representasi dicapai secara implisit namun bersih lewat *shared attention* di dalam jendela SWA-2048.
- **Mengapa MTP (`D=1`) tidak digabung langsung ke mini-experiment 160M:**
  Sesuai *Gloeckle et al. (ICML 2024)*, Multi-Token Prediction justru sering menurunkan performa pada skala kecil (`<= 300M–1B`) akibat *capacity bottleneck* (pada `config_proxy_160m.json`, ~47% parameter dipakai `vocab=98,304`). MTP diuji terpisah hanya jika skala mencapai `>= 1.37B–3B` (dan dimatikan pada fase `32K–128K` agar tidak membebani LM-head CE VRAM).

---

## 2. Kebijakan 4 Dimensi + Alignment (180B & 220B — `clkt_180b_crossicpt.json` / `clkt_220b_crossicpt.json`)

### A. Dimensi 1 — Token & Fertility (`vocab_10`)
- Slot alignment tetap **10%** (`18B` dari 180B atau `22B` dari 220B) dengan **0% overhead FLOPs/VRAM**.
- Pemotongan chunk dihitung berdasarkan **token aktual `vocab_10`** (kalibrasi bytes/token: `ID 4.19`, `JA 3.73`, `EN 3.50`, `KO 3.41`, `AR 3.25`, `ZH 2.88`) pada batas paragraf/kalimat, bukan potongan byte mentah.
- Subkuota alignment bebas terjemahan sintetis:
  - `crossic_pt_wiki` (**55%**): Wikipedia QID comparable 6 bahasa (lintas STEM, History, Geography, Humanities, Math).
  - `crossic_pt_docs` (**20%**): Dokumentasi teknis comparable (MDN Web Docs, ProGit, OWASP/ASVS, OpenAlex comparable).
  - `crossic_pt_multiway` (**15%**): Dokumen comparable multi-bahasa alami (WikiMatrix, TED Talks, Wikisource comparable).
  - `anchor` (**10%**): Label entitas & terminologi Wikidata QID (murni nama/definisi lintas aksara, 0 tag `<|translate|>`).

### B. Dimensi 2 — 6 Bahasa (`EN, JA, ID, KO, ZH, AR` — 30 Arah)
- **Rotasi bahasa pembuka merata** (~16.7% per bahasa) — dilarang selalu mulai dari `<|lang_en|>`.
- **Perlindungan 20 arah Non-EN (`non_en_direct_min_share >= 0.40`):** Pasangan Non-EN (`KO↔ID`, `AR↔JA`, `ZH↔ID`, dll.) dipasangkan langsung (*hub-less pairing*) tanpa harus melewati Inggris.
- **Pertahankan *incidental bilingualism* alami:** Filter pembersih monolingual tidak boleh membuang teks alami yang mengandung istilah asing dalam kurung atau *code-switching* organik.

### C. Dimensi 3 — Semua Domain
| Kelompok Domain | Kebijakan CrossIC-PT |
| :--- | :--- |
| **Knowledge (STEM, Medicine, History, Geography, Humanities, Math)** | **CrossIC-PT Aktif Penuh** (Wikipedia QID lintas 8 domain + OpenAlex + artikel konsep matematika/kedokteran). |
| **Code & Cybersec** | **CrossIC-PT Docs & QID Aktif** (MDN, ProGit, OWASP/ASVS, Wikipedia QID Cybersec/Cryptography, repo code multibahasa). |
| **General Web & Fiction** | **Monolingual Bersih (JANGAN dipaksa CrossIC-PT)** — menghindari pasangan topik tidak akurat yang merusak language modeling loss. |

### D. Dimensi 4 — 6 Fase Context (`4K → 8K → 16K → 32K → 64K → 128K`)
| Fase | Porsi (`5D_PLAN`) | `chunk_tokens` | `max_langs` / window | `max_total_tokens` | Fokus CrossIC-PT |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`base_4k`** | **65%** | `320` | `2` | `3,600` | **Fondasi ruang konsep!** Aktif sejak step 1; semua 30 arah (termasuk 20 Non-EN) masuk penuh di `SWA=2048`. |
| **`mid_8k`** | **15%** | `384` | `3` | `7,400` | Multi-bahasa 3 bahasa per topik QID dalam satu window. |
| **`long_16k`** | **8%** | `448` | `6` | `15,000` | Multi-bahasa 4–6 bahasa sekaligus per topik QID. |
| **`long_32k`** | **6%** | `512` | `6` | `30,000` | Artikel ensiklopedia & dokumentasi teknis panjang berselang-seling. |
| **`long_64k`** | **4%** | `768` | `6` | `60,000` | Dokumen comparable panjang utuh + repo code 64K (porsi dijaga ~8–10%). |
| **`long_128k`** | **2%** | `1,024` | `6` | `120,000` | Annealing kualitas tertinggi + *short-context replay* 4K (masih `<= swa_window/2`). |

---

## 3. Catatan Audit Disk D: (Korpus Lokal `~157 GB` / `~340B+` Token)
- **Aset siap pakai:** `corpus_175b` (175.5B, termasuk `02e_multilingual_parallel` 10B: WikiMatrix 857M, TED Talks 723M, OPUS Non-EN 841M), `corpus_opsi1_103b` (~103B AR+ZH), `corpus_50b_ext` (45.7B), `corpus_balance_25b` (23.3B), `corpus_6tier_balanced_98k` (5.52 GB), `corpus_128k_natural` (0.99 GB), `fresh_2026_corpus` (0.38 GB: MDN 60.5 MB, OWASP/CTF/Wiki 6-lang), ditambah `data/crossic_pt_corpus/wiki_qid_6lang_comparable.jsonl` (Wikipedia QID Vital L4 6-bahasa).
- **Guard file corrupt:** Seluruh builder wajib melewati direktori `*corrupt_skip*` (khususnya `D:\transformer_175b_data\corpus_balance_25b\03g_exfat_corrupt_skip\03g_0000.tok.zst` yang rusak exFAT).

---

## 4. Protokol Mini-Experiment Kausal (`Arm A0` vs `Arm A1`, 160.8M, Budget ≤ `$1.10`)
- **Shared Warm-Start (`180M` tok):** Prosa bersih 6 bahasa (`12 MB/lang`) + `entity_aliases_only.txt` (`TW_W_MIXED=0.025`, 0 nilai fakta, 0 `<|translate|>`).
- **Kontrol Kausal 100% Setara (0% Terjemahan Sintetis):**
  - **`Arm A0` (Baseline Monolingual Terpisah, `90M` tok):** Dokumen comparable asli (Wikipedia QID + MDN + OWASP/ProGit) yang **100% sama potongan teksnya** dengan `Arm A1`, tetapi **dipisah ke masing-masing folder bahasa dan diacak independen** (tidak pernah bersebelahan dalam 1 window 4K).
  - **`Arm A1` (CrossIC-PT 10% SWA-Aware, `90M` tok):** Dokumen comparable asli yang **100% sama**, tetapi di-packing berselang-seling per `320` token lewat `render_crossic_pt_chunks()` mencakup **30/30 arah** dengan **0 tag `<|translate|>`**.
  - **Fakta uji terkontrol (100% identik di A0 & A1):** 360 fakta (`180 dev`, `180 test`, 50% Track 1 + 50% Track 2, 6 parafrasa di `src_lang` saja) + 60 `unseen`, 0 kebocoran (`audit_crosslingual_leakage.py` PASS).
- **Kriteria Keputusan Go / Hybrid / No-Go:**
  - **GO (Pure CrossIC-PT):** `Arm A1` menurunkan Target NLL lintas-bahasa secara signifikan (`95% CI < 0`) dibanding `Arm A0` di `tgt_all_30` & Track 1, `unseen` netral, retensi sumber `>= 95%`.
  - **HYBRID (0% LLM Synthetic):** Jika CrossIC-PT unggul signifikan di Track 1 & NLL tetapi tipis di Track 2 lintas-aksara, skala 1.37B memakai **CrossIC-PT (7–8%) + jangkar entitas/istilah alami Wikidata/WikiMatrix (2–3%)**.
