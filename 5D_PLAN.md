# 5D Plan — Cross-Lingual Knowledge Transfer

Target kedua rencana: model 1.37B dapat menjawab pertanyaan dalam EN, JA, ID, KO, ZH, atau AR tentang fakta yang dipelajari hanya dalam salah satu bahasa lain. Contoh: fakta fiksi ilmiah hanya muncul dalam EN saat pretraining, lalu model menjawab dalam JA tanpa dokumen sumber di prompt. Ini berbeda dari menerjemahkan konteks yang diberikan saat inferensi.

Pilih **satu** anggaran total, bukan 180B + 220B. B = miliar token non-padding yang diproses, termasuk paparan ulang. Semua kuota adalah usulan eksperimen tanpa distilasi dari LLM teacher. Lihat [audit dan panduan implementasi](CROSS_LINGUAL.md).

### Lima dimensi yang berlaku untuk kedua rencana

| Dimensi | Kebijakan |
|---|---|
| Token | Hitung token aktual setelah tokenisasi, deduplikasi, packing dan masking. Laporkan token unik, token terpapar dan token target loss secara terpisah. |
| Bahasa | Jaga kemampuan memahami dan menghasilkan setiap bahasa. Jangan paksa setiap domain terbagi rata. Tandai kode netral dan teks multibahasa secara terpisah. |
| Domain | Petakan sepuluh kelompok masterplan ke empat pos anggaran. Pengetahuan mencakup matematika, ilmu alam, ilmu terapan, humaniora, ilmu sosial, interdisipliner dan keamanan defensif. Catat bahasa sumber setiap fakta uji. |
| Context | Naikkan batas 4K → 8K → 16K → 32K → 64K → 128K secara bertahap. Pertahankan contoh pendek. Di atas 32K perlu validasi konfigurasi, memori dan kualitas terlebih dahulu. |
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
