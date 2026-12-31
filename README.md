# transformer_1b_cuda

Implementasi CUDA C++ mandiri untuk decoder kausal *dense* **~1,37 miliar parameter**
(1.373.746.432) enam bahasa: **EN / ID / JA / KO / ZH / AR**. Arsitektur: GQA,
hybrid local/global attention, dual RoPE, SwiGLU, weight tying, dan QK-Norm —
tanpa dependensi PyTorch saat training.

**Status jujur:** yang terbukti kuat adalah *kapasitas arsitektural*. Belum ada
checkpoint hasil scoring 260B token di `results/`. Jendela 128K adalah plafon
konfigurasi, bukan panjang recall terukur. Baca
[`LLM_SPECIFICATION.md`](LLM_SPECIFICATION.md) sebelum mengutip angka apa pun.

## Arsitektur ([`config_1b_128k.json`](config_1b_128k.json))

| Komponen | Nilai |
|---|---|
| `d_model` / `n_layers` | 2.048 / 26 |
| `n_q_heads` / `n_kv_heads` / `d_head` | 32 / 8 / 64 (GQA 4:1, 512 kanal KV) |
| `ffn_dim` | 5.632 (SwiGLU, 3 matriks per layer) |
| `vocab_size` | 98.304 (16 ID spesial, 256 basis byte, 98.032 merge) |
| `max_seq_len` | 131.072 |
| Attention | global tiap 4 blok + blok terakhir; sisanya jendela kausal lokal 2.048 |
| RoPE | lokal `theta=10.000`, global `theta=5.000.000` |
| Normalisasi | RMSNorm + QK-Norm per head (gain 64 entri, dipakai bersama) |
| Optimizer | AdamW decay 0,1 / clip 1,0 (Muon opsional di CLI) |
| Bahasa | `en, ja, id, ko, zh, ar` |

Config 32K tersedia di [`config_1b.json`](config_1b.json) (`rope_theta` global 500.000),
ditambah proxy kecil [`config_proxy_120m.json`](config_proxy_120m.json) dan
[`config_proxy_160m.json`](config_proxy_160m.json) untuk eksperimen transfer.

## Struktur repo

| Path | Isi |
|---|---|
| `transformer/` | config loader, runtime arsitektur, forward/backward CPU, loop training |
| `cuda/` | kernel attention, GEMM, dan `train_step.cuh` |
| `bpe/`, `vocab_10/`, `bpe_v10.bin` | tokenizer BPE 98k yang aktif |
| `tools/` | `infer` (CPU), `train_bpe`, `dataset_check`, `test_clkt_packer` |
| `infer_cpp/` | build alternatif `infer` yang berdiri sendiri |
| `llm_data_pipeline/` | kurasi, mixing, packing, dan audit korpus |
| `scripts/` | preflight, konversi, pipeline Domain #13, pembuktian CLKT |
| `eval_data/`, `results/` | probe CLKT dan artefak evaluasi tersimpan |
| `docs/` | dokumen pendukung (algoritma, katalog data, kuantisasi) |

## Build dan jalankan

```bash
# Trainer CUDA (butuh CUDA Toolkit >= 12; sesuaikan arsitektur GPU)
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j

# Opsi lengkap pretraining (budget token, curriculum, CLKT, evaluasi)
./build/train_pretrain_cuda --help

# SFT / DPO / RL
./build/train_sft_cuda --help
```

```bash
# Inferensi CPU portabel
cmake -B build_tools -S tools && cmake --build build_tools -j
./build_tools/infer --help
```

Build root **tidak** menyertakan `tools/` maupun `infer_cpp/`; keduanya proyek CMake
terpisah. Untuk GPU, `scripts/infer_gpu.py` tersedia tetapi masih melakukan prefill
seluruh prompt — lihat peringatan memori di
[`LLM_SPECIFICATION.md` §2](LLM_SPECIFICATION.md).

## Dokumentasi

| Dokumen | Isi |
|---|---|
| [`LLM_SPECIFICATION.md`](LLM_SPECIFICATION.md) | spesifikasi model, akuntansi konteks, prakiraan per checkpoint, bukti rilis |
| [`LLM_FULL_PIPELINE.md`](LLM_FULL_PIPELINE.md) | kontrak pretraining, satu langkah optimizer, post-training, throughput terukur |
| [`LLM_DATA_PIPELINE_SPECIFICATION.md`](LLM_DATA_PIPELINE_SPECIFICATION.md) | pipeline data 6 bahasa dan mode kegagalannya |
| [`CLKT_ANALYSIS.md`](CLKT_ANALYSIS.md) | apa yang benar-benar ditetapkan eksperimen transfer lintas bahasa |
| [`PREDICTABLE_UPGRADE.md`](PREDICTABLE_UPGRADE.md) | jalur upgrade yang dapat diprediksi |
| [`LLM_SOURCE_INDEX.md`](LLM_SOURCE_INDEX.md) | indeks sumber kode dan artefak |
| [`5D_PLAN.md`](5D_PLAN.md) | rencana token 260B v3.5 (4 dimensi + bahasa) |
| [`HACKING_PLAN.md`](HACKING_PLAN.md) | Domain #13: 14,20B token, 6 bahasa, 8 fase konteks |
| [`CLKT_BUGFIX_BACKLOG.md`](CLKT_BUGFIX_BACKLOG.md) | bug CLKT yang masih terbuka |

## Jebakan yang sudah terbukti

- **Simpan config hasil resolusi bersama bobot.** Loader tetap kompatibel dengan JSON
  lama; menghilangkan kunci hybrid attention atau QK-Norm mengubah komputasi walau
  dimensinya sama. Nama file yang mengandung "1b" tidak cukup.
- **Konteks bersifat strict.** Untuk generasi `P < C` dan `1 ≤ new ≤ C−P`; gunakan
  `--strict_context` agar luapan terlihat. `--ctx` hanya menurunkan plafon.
- **Manifest bergantung newline.** Hash teks CLKT cocok setelah CRLF direkonstruksi;
  kunci UTF-8 LF saat pembuatan dan checkout.
- **Scorer kandidat bisa membaca prefix yang tertimpa** pada ring cache lokal;
  bandingkan prefill segar vs cache pada 2.047/2.048/2.049.

## Aturan kerja

Panduan kontribusi, gaya kode, dan format commit ada di [`CLAUDE.md`](CLAUDE.md)
(Conventional Commits: `feat(scope): ringkasan`).
