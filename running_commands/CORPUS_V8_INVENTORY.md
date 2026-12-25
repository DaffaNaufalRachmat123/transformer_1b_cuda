# Inventaris pretrain v8 lokal setelah penggabungan TS

Basis: panjang file `*.txt` yang benar-benar ada di lima bucket `data/corpus_pretrain_v8`, dalam GB desimal. `typescript_metadata/current_composition.json` di bawah direktori itu memuat byte per file, sehingga total dapat diperiksa tanpa mengandalkan `stats.json` yang dibuat sebelum penggabungan. Token estimasi memakai rasio byte/token historis per bucket.

| Bucket | Jumlah shard | GB | Porsi byte | Estimasi miliar token |
|---|---:|---:|---:|---:|
| Jepang | 7 | 7,000 | 25,91% | 1,897 |
| Inggris | 8 | 6,500 | 24,05% | 1,693 |
| Matematika | 20 | 5,156 | 19,08% | 1,477 |
| Kode | 22 | 4,852 | 17,96% | 1,586 |
| Campuran | 7 | 3,514 | 13,00% | 0,930 |
| **Total** | **64** | **27,022** | **100%** | **7,582** |

Jepang: Wikipedia, CulturaX, mC4. Inggris: FineWeb, FineWeb-Edu, Wikipedia, OpenWebText. Matematika: FineMath, OpenWebMath, GSM8K, MetaMath, dan sumber matematika dari SFT/RL. Campuran: korpus paralel EN–JA, fakta EN/JA, QA/KFTT, sains dan commonsense.

Di bucket kode, nama shard mengidentifikasi kelompok sumber: StarCoder (2,250 GB campuran); JavaScript (1,177 GB); Java (310 MB); PHP (299 MB); Kotlin (237 MB); TS/TSX (208 MB); Go (121 MB); textbook Python (105 MB); Code Contests (88 MB); OSS multibahasa (40 MB); Ruby (19 MB). Shard multibahasa tidak diatribusikan ulang ke satu bahasa. Angka per bahasa yang disebut eksplisit tidak mencakup kemunculannya di shard campuran.

Sepuluh shard khusus TS/TSX = **207.613.460 byte**, termasuk pembatas dokumen. Dari 26.770 dokumen, **21.678 TS** memakai 188.943.696 byte dan **5.092 TSX** memakai 18.669.764 byte. Jumlah aktual hasil encoder `bpe_v9` untuk gabungan: **62.657.794 token**. Ini 4,28% byte bucket kode atau 0,77% byte keseluruhan. Proporsi byte bukan distribusi sampling. Contoh dengan `TW_W_CODE=0.19`: peluang pemilihan shard TS/TSX khusus ≈ 19% × 4,28% = 0,81%. Periksa `TW_W_*` aktual di worker untuk distribusi run tersebut.
