# PLAN — Transformer 1B CUDA (EN / JA / ID Trilingual)

Rencana teknis end-to-end untuk melatih model bahasa **~1.0B parameter (1,006.14M)** berbasis CUDA C++ dengan **QK-Norm**, dukungan trilingual seimbang (**EN / JA / ID**), **translasi 3-arah (EN↔JA, EN↔ID, JA↔ID)**, **fakta & pengetahuan umum**, **sains/STEM**, **matematika**, **coding reasoning**, dan **dialog multi-turn**.

---

## 1. Spesifikasi Arsitektur Model (`config_1b.json`)

| Parameter | Nilai | Catatan |
|---|---|---|
| `vocab_size` (`V`) | `65536` | Trilingual BPE baru (EN + JA + ID + code + math) |
| `d_model` (`D`) | `1792` | `28 × 64`, `D % 8 == 0` dan `D <= 2048` (vectorized `uint4` RMSNorm) |
| `n_layers` (`L`) | `26` | Depth identik dengan 527M, lebih lebar & stabil |
| `n_q_heads` (`QH`) | `28` | GQA 4:1 |
| `n_kv_heads` (`KVH`) | `7` | `kv_dim = 448` (hemat KV-cache 4×) |
| `d_head` (`DH`) | `64` | Mempertahankan jalur cepat WMMA FlashAttention-2 (`cuda/attn_kernels.cuh`) |
| `ffn_dim` (`FFN`) | `4864` | SwiGLU `≈ 2.71 × D`, kelipatan 256 (`FFN % 8 == 0`) |
| `max_seq_len` | `2048` | RoPE `theta = 500000.0` |
| `qk_norm` | `true` | Per-head RMSNorm pada `Q` dan `K` sebelum RoPE (`q_norm`, `k_norm` `[64]`, `wd = 0`) |
| `weight_tying` | `true` | Embedding input & LM head berbagi bobot |
| **Total Parameter** | **1,006,141,440 (1006.14M)** | **888.70M** non-embed + **117.44M** embed |

### Detail QK-Norm
- **Lokasi**: diterapkan per-head pada `Q` (`[B, S, HQ, DH]`) dan `K` (`[B, S, HKV, DH]`) tepat setelah proyeksi `Wq`/`Wk` dan **sebelum** RoPE.
- **Parameter per layer**: `layer.{l}.q_norm.weight` (`[DH]`) dan `layer.{l}.k_norm.weight` (`[DH]`), inisialisasi `1.0`, `eps = 1e-6`, `weight_decay = 0.0`.
- **Layout checkpoint**: 11 tensor per layer (`wq, wk, wv, wo, w1, w2, w3, rms_attn, rms_ffn, q_norm, k_norm`), backward-compatible dengan loader lama (fallback ones jika tensor tidak ada).
- **Manfaat**: mencegah *attention logit explosion* di FP16 pada skala 1B dan konteks 2048, sehingga training lebih stabil tanpa harus menurunkan LR terlalu agresif.

---

## 2. Tokenizer Trilingual 65,536 BPE (Wajib Baru)

Tokenizer `vocab_9` sebelumnya (49k, EN/JA saja) memecah teks Indonesia menjadi subword pendek. Untuk 1B trilingual, latih tokenizer BPE baru `vocab_10` (`V = 65536`):

### Special Token IDs (Tetap Konsisten)
- `0`: `<|endoftext|>` (BOS)
- `1`: `<|system|>`
- `2`: `<|user|>`
- `3`: `<|assistant|>`
- `4`: `<|end|>` (EOS)
- `11`: `<|lang_id|>`, `12`: `<|lang_en|>`, `13`: `<|lang_ja|>`, `14`: `<|lang_ko|>`
- `15`: `<|pad|>`
- Token reasoning (`<|think|>`, `<|/think|>`) dipertahankan untuk SFT/DPO/RL.

### Korpus Training Tokenizer (~4–6 GB teks bersih, seimbang byte)
| Bagian | Proporsi Byte |
|---|---|
| English (web/wiki/books/science) | 28% |
| Japanese (web/wiki/books/science) | 28% |
| Indonesian (web/wiki/news/books/science) | 28% |
| Code + Math (Python, C/C++, JS/TS, SQL, LaTeX/GSM/STEM) | 16% |

### Target Kualitas Tokenizer (`bytes/token`)
- **EN**: ~3.8 – 4.2 bytes/token
- **ID**: ~3.5 – 4.0 bytes/token
- **JA** (UTF-8 3 byte/kanji-kana): ~4.2 – 5.0 bytes/token
- **Code**: ~3.0 – 3.5 bytes/token

---

## 3. Metode Byte-Token Balancing (EN / JA / ID)

Agar ketiga bahasa menerima **kapasitas informasi yang setara** tanpa bias fertilitas tokenizer:

1. Setelah `vocab_10` selesai, ukur rata-rata fertilitas `f(L, d)` (**UTF-8 bytes per token**) untuk setiap bahasa `L ∈ {EN, JA, ID}` pada setiap domain `d` menggunakan sampel 50 MB per `(L, d)`.
2. Untuk target **kesetaraan byte (1 : 1 : 1)** di dalam domain `d`, porsi **token** bahasa `L` adalah:

   $$t(L \mid d) = \frac{1 / f(L, d)}{\sum_{L' \in \{\text{EN, JA, ID}\}} 1 / f(L', d)}$$

   Dengan demikian, total byte yang dilihat model per bahasa identik: `tokens(L) × f(L, d) = const`.
3. Contoh estimasi (sebelum pengukuran final `vocab_10`):
   - Jika `f(EN) = 4.0`, `f(ID) = 3.7`, `f(JA) = 4.6` bytes/token:
   - `1/f`: EN = `0.250`, ID = `0.270`, JA = `0.217` (jumlah `0.737`)
   - Share token per bahasa: **EN 33.9%**, **ID 36.6%**, **JA 29.5%** → menghasilkan **33.3% / 33.3% / 33.3% byte**.
4. Terapkan share token final ke bobot sampling `TW_W_*` di `transformer/pretrain_dataset.h` (atau proporsi shard pra-tokenisasi) dan verifikasi dengan dry-run batch sampler (1000 batch) bahwa rasio byte EN:JA:ID berada dalam toleransi **±2%**.

---

## 4. Rencana Data Pretraining (Stage 1)

### Budget Token
- **Target utama (Chinchilla 20×)**: **20B token** (~80 GB teks UTF-8 bersih).
- **Target stretch (over-train 1B untuk kualitas tinggi)**: **30B–40B token** jika anggaran GPU memungkinkan.

### Komposisi Domain & Bahasa (Target 20B Token)

| Domain | Share Token | Token (20B) | Pembagian Bahasa | Sumber & Kurasi |
|---|---:|---:|---|---|
| **1. General Web & Books** | 32% | 6.4B | EN / JA / ID byte-balanced (1:1:1) | FineWeb-Edu (EN), FineWeb-2/MC4/CC-JA bersih (JA), FineWeb-2/CulturaX/Wikipedia/berita ID bersih (ID). Filter dedup MinHash + perplexity + panjang. |
| **2. 3-Way Translation (Parallel)** | 12% | 2.4B | 6 arah setara (400M/arah): EN→JA, JA→EN, EN→ID, ID→EN, JA→ID, ID→JA | OPUS (NLLB, CCMatrix, TED2020, Tatoeba, JParaCrawl, WikiMatrix) + back-translation terverifikasi untuk memperkuat pasangan JA↔ID. Format dokumen paralel bergantian + tag bahasa `<\|lang_*\|>`. |
| **3. Facts, Knowledge & Encyclopedia** | 8% | 1.6B | EN / JA / ID byte-balanced (1:1:1) | Wikipedia EN/JA/ID penuh (bersih, tanpa stub), Wikidata-derived factual paragraphs, ensiklopedia & QA faktual. |
| **4. Science & STEM** | 9% | 1.8B | EN 45%, JA 27.5%, ID 27.5% (byte-balanced utk JA/ID) | Textbook/arXiv/PubMed/OpenStax (EN), artikel sains & buku ajar (JA/ID), terjemahan berkualitas tinggi materi STEM EN→JA/ID. |
| **5. Math & Symbolic Reasoning** | 9% | 1.8B | EN 45%, JA 27.5%, ID 27.5% | OpenWebMath, FineMath, Proof-Pile-2, soal & pembahasan matematika SMA/Olimpiade dalam EN, JA, ID (termasuk langkah aljabar/LaTeX bersih). |
| **6. Coding & Coding Reasoning** | 20% | 4.0B | Code (Python, C/C++, JS/TS, Bash, SQL, Go, Rust) + komentar/penjelasan EN/JA/ID | The Stack v2 (filtered permissively), commit diffs, issue/PR discussions, textbook algoritma, sintesis penjelasan kode & debugging step-by-step dalam EN/JA/ID. |
| **7. Dialogue & Instructional Prose** | 10% | 2.0B | EN / JA / ID byte-balanced (1:1:1) | Forum QA bersih (StackExchange, Quora-like, QA JA/ID), transkrip wawancara, dialog multi-turn natural. |
| **Total** | **100%** | **20.0B** | **EN ≈ 36%, JA ≈ 31%, ID ≈ 33% (token); byte hampir setara** | Semua sumber melewati dedup lokal + global & filter kontaminasi benchmark. |

### Jadwal Pretraining (2-Phase Annealing)
- **Phase 1 (0 → 17B token, 85%)**: `seq=2048`, `lr_peak = 3e-4` (warmup 2,000 step, cosine decay ke `6e-5`), `wd = 0.1`, `grad_clip = 1.0`, `loss_scale = 4096`.
- **Phase 2 — Mid-training / Annealing (17B → 20B token, 15%)**: cosine decay cepat dari `6e-5` ke `1e-5` dengan upsampling data kualitas tertinggi (**Coding reasoning + Math + Science + 3-way Translation + Facts** naik ke ~70% porsi) untuk mendongkrak reasoning dan akurasi faktual.

---

## 5. Rencana Data SFT (Stage 2)

Target: **300K – 500K contoh chat berkualitas tinggi** (~250M – 400M token, 2–3 epoch, `seq=2048`, `lr = 1.5e-5 → 1.5e-6`, assistant-only loss mask).

| Kategori SFT | Proporsi | Bahasa | Cakupan & Format |
|---|---:|---|---|
| **3-Way Translation (6 arah)** | 18% | EN↔JA, EN↔ID, JA↔ID (3% per arah) | Kalimat pendek, paragraf, istilah teknis/sains, register formal vs kasual (termasuk *keigo* JA & baku/santai ID). |
| **Coding & Coding Reasoning** | 24% | EN / JA / ID (33/33/33) | Menulis fungsi, debugging, code review, kompleksitas algoritma, SQL/regex; gunakan blok `<\|think\|>...<\|/think\|>` untuk soal multi-langkah. |
| **Math & Step-by-Step Reasoning** | 16% | EN / JA / ID (33/33/33) | Aritmatika, aljabar, kalkulus dasar, probabilitas, soal cerita (GSM8K/MATH-style) dengan `<\|think\|>` terverifikasi jawabannya. |
| **Science & STEM QA** | 12% | EN / JA / ID (33/33/33) | Fisika, kimia, biologi, CS; penjelasan konsep + perhitungan + pilihan ganda dengan alasan. |
| **Facts & Grounded Knowledge** | 10% | EN / JA / ID (33/33/33) | Tanya jawab faktual singkat & ringkas, ekstraksi konteks, plus contoh **abstention** ("tidak diketahui") agar menekan halusinasi. |
| **Multi-turn Dialogue & Instruction Following** | 20% | EN / JA / ID (33/33/33) | Percakapan 2–6 turn, ringkasan, penulisan ulang, format terstruktur (JSON/tabel/poin), dan kepatuhan bahasa (jawab dalam bahasa user kecuali diminta menerjemahkan). |

### Aturan Kualitas SFT
- Semua contoh coding & math wajib lolos **execution/answer verification** sebelum masuk dataset.
- Seimbangkan panjang respons dan distribusi bahasa (`EN:JA:ID ≈ 1:1:1` per kategori).
- Pisahkan file `*_eval.jsonl` / `*_holdout.jsonl` (otomatis dilewati oleh `load_sft_data`).

---

## 6. Rencana Data DPO (Stage 3)

Target: **60K – 100K pasangan `(prompt, chosen, rejected)`** (1 epoch, `seq=2048`, `lr = 5e-6`, `dpo_beta = 0.1`, `dpo_max_margin = 4.0`).

### Strategi Generasi Pasangan
- **50% On-policy** (gunakan `scripts/dpo_onpolicy_generate.py` dari `ckpt_sft_final.safetensors` untuk menghasilkan kandidat `rejected` yang benar-benar mencerminkan kesalahan model).
- **50% Curated/Synthetic** untuk pasangan kontras tajam di semua 3 bahasa.

| Fokus DPO | Proporsi | Apa yang Dibedakan (`chosen` vs `rejected`) |
|---|---:|---|
| **3-Way Translation Fidelity** | 20% | Terjemahan akurat, natural, tanpa teks bahasa sumber tersisa vs literal kaku / salah bahasa / halusinasi. |
| **Coding & Debugging** | 25% | Solusi lolos unit test + penjelasan jelas vs bug edge-case / sintaks salah / bertele-tele. |
| **Math & Science Accuracy** | 20% | Langkah benar & jawaban akhir cocok vs salah hitung / lompat langkah / alasan keliru. |
| **Factual Honesty (Anti-Hallucination)** | 15% | Fakta benar atau mengaku tidak tahu vs mengarang fakta/tanggal/kutipan. |
| **Dialogue Quality & Language Consistency** | 20% | Ringkas, relevan, konsisten EN/JA/ID, berhenti bersih di `<\|end\|>` vs repetitif / campur bahasa tidak diminta / tidak berhenti. |

---

## 7. Rencana Data & Verifier RL / GRPO-lite (Stage 5)

Target: **20K – 40K prompt terverifikasi** (`train_sft_cuda --stage 5`, `n_samples = 6`, `rl_max_new = 512`, `rl_beta = 0.1`, `lr = 5e-6`, `temp = 0.8`).

### Perluasan `scripts/rl_verifier.py`
Saat ini verifier sudah mendukung eksekusi kode & beberapa aturan dasar. Untuk 1B trilingual multi-domain, perluas dengan **deterministic/rule-based verifiers** per tipe task (`task_type` di JSONL):

| `task_type` | Proporsi | Mekanisme Reward (`[-1.0, +1.0]`) |
|---|---:|---|
| `coding` (EN/JA/ID) | 35% | Sandbox execution against hidden unit tests (pass ratio) + penalti format/timeout. |
| `math` (EN/JA/ID) | 25% | Ekstraksi jawaban akhir (exact/numeric/SymPy equivalence) + bonus format `<\|think\|>...<\|/think\|>` yang rapi & tanpa loop. |
| `science_mcq` / `science_num` | 15% | Exact match opsi/nilai numerik dengan toleransi unit & angka penting. |
| `translation` (6 arah) | 15% | Reference chrF++ / BLEU + language-ID check target language + penalti copy-source atau output kosong. |
| `facts_exact` | 10% | Normalized exact/alias match pada jawaban faktual terstruktur + penalti over-verbose/halusinasi. |

**Guardrail RL**:
- Penalti repetisi n-gram dan penalti tidak menutup `<|end|>`.
- Pantau KL divergence terhadap `ref_model` (`ckpt_dpo_final.safetensors` atau `ckpt_sft_final.safetensors`) agar kemampuan dialog tidak regresi.

---

## 8. Evaluasi & Kriteria Kelulusan

Evaluasi dijalankan periodik selama pretraining dan setelah setiap stage post-training:

1. **Byte-Parity Validation (Pretraining)**
   - Ukur **Bits-per-Byte (BPB)** pada holdout bersih EN, JA, ID secara terpisah.
   - Kriteria sehat: kurva BPB ketiga bahasa turun sejajar tanpa salah satu bahasa tertinggal jauh.
2. **3-Way Translation (6 Arah)**
   - Holdout FLORES-200 / paralel bersih untuk `EN→JA, JA→EN, EN→ID, ID→EN, JA→ID, ID→JA`.
   - Metrik: **chrF++** dan **BLEU** (plus COMET jika tersedia).
3. **Facts, Science & Math (EN / JA / ID)**
   - Facts/QA: TriviaQA/MMLU-subset (EN) + terjemahan/native QA (JA, ID).
   - Science: ARC-Challenge / SciQ / GPQA-lite (EN/JA/ID).
   - Math: GSM8K + MGSM (EN, JA) + padanan ID.
4. **Coding Reasoning**
   - HumanEval / MBPP (Python) + prompt berbahasa EN, JA, ID (pass@1).
5. **Dialogue & Stability**
   - Uji multi-turn EN/JA/ID: kepatuhan bahasa, tidak repetitif, berhenti bersih di `<|end|>`.
   - Uji CUDA kernel correctness sebelum training panjang: `./build/grad_check` (termasuk 96-probe 2-layer GQA + QK-Norm vs FP64 FD).

---

## 9. Estimasi VRAM, Throughput & Jadwal Hardware

Referensi target GPU: **RTX 4080S 40GB** (atau setara 40–48GB seperti A100 40GB / L40S 48GB):

| Stage | Config (`seq=2048`) | Estimasi VRAM | Estimasi Throughput (4080S 40GB) |
|---|---|---:|---:|
| **Pretrain (Stage 1)** | `B=1` / `B=2` | ~20.0 GiB / ~23.6 GiB | ~6.2K – 7.5K tok/s |
| **SFT (Stage 2)** | `B=2` | ~23.6 GiB | ~5.4K – 6.4K tok/s |
| **DPO (Stage 3)** | `B=1` / `B=2` | ~22.1 GiB / ~25.6 GiB | ~4.0K – 4.7K tok/s |
| **RL / GRPO (Stage 5)** | `B=1, G=6, max_new=512` | ~24–28 GiB | Bergantung panjang rollout & verifier |

### Catatan Praktis
- Untuk **20B token pretraining** pada 1× 4080S (~7K tok/s) dibutuhkan ~790 GPU-jam; untuk eksekusi cepat disarankan **multi-GPU DDP (`--ddp --num_gpus N`)** atau GPU kelas A100/H100 saat tahap pretraining penuh, sementara **smoke test, grad_check, SFT, DPO, dan RL** sangat nyaman dijalankan di 1× GPU 40GB.
- Sebelum run penuh, selalu jalankan:
  1. `cmake --build build --target grad_check && ./build/grad_check` (pastikan semua tes termasuk **QK-Norm** PASS).
  2. Smoke pretrain 500 step pada `config_1b.json` untuk memverifikasi VRAM, throughput, dan stabilitas loss/grad_norm.
