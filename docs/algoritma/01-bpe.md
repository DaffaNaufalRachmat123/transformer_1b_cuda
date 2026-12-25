# 01 · BPE: dari byte ke ID yang dipahami model

[Indeks](../ALGORITMA_END_TO_END.md) · Berikutnya: [Pre-training](02-pre-training.md)

**Yang dipelajari di sini adalah kamus dan aturan penggabungan, bukan bobot Transformer.** ID adalah alamat baris dalam matriks embedding. Dua tokenizer berukuran 49.152 belum tentu kompatibel: jika ID yang dahulu berarti `ab` kini berarti `ka`, bobot baris itu tetap menyandikan arti lama.

## A. Belajar kosakata dari korpus

| Urutan | Masukan → keluaran | Cara kerja proyek |
|---|---|---|
| 1 | Direktori sumber → sampel teks | CLI menerima beberapa sumber dan anggaran per sumber. Contoh resep **v8** mengambil JA/EN/code/math sebanyak 2.000/1.300/1.100/600 MiB, tanpa `mixed` agar fakta bertemplate yang berulang tidak menghabiskan slot merge. Ini bukan spesifikasi campuran v9 atau campuran pre-training. |
| 2 | Token khusus + byte → alfabet dasar | 16 ID khusus diikuti 256 nilai byte. Jika nilai byte adalah $b$, ID dasar $=16+b$. Simbol internal untuk byte dibuat reversibel; jumlah byte UTF-8 suatu karakter tidak selalu satu. |
| 3 | Teks → daftar pretoken | Pertahankan newline/tab/indentasi. Paling banyak satu spasi terakhir sebelum kata melekat ke kata itu. Trainer membagi teks non-whitespace menurut kelas aksara, memisahkan digit dan tanda baca CJK, dan membatasi panjang run sekitar 48 byte mentah. |
| 4 | Pretoken → histogram | Kumpulkan frekuensi $f(w)$ setiap pretoken. `train()` mengabaikan pretoken dengan $f(w)<\text{min_freq}$ (default 15) saat **belajar**. Ini tidak berarti pretoken langka menjadi tak terwakili saat **encode**. |
| 5 | Urutan simbol → penghitung pasangan | Untuk setiap pretoken $w=(w_1,\dots,w_n)$, tiap pasangan bersebelahan menyumbang $f(w)$. Hitungan lokal tiap thread digabung. Ambang masuk tracker bergantung kelas token kiri: misalnya 25 untuk byte huruf ASCII, 20 untuk digit atau tanda kode tertentu, 10 untuk byte CJK tertentu. |
| 6 | Kandidat → ID baru | Bila ada seed merge yang valid, trainer dapat menerapkannya lebih dulu. Sesudah itu ambil kandidat terbesar dari max-heap, lewati entri usang dengan mencocokkan hitungannya ke map. Ganti pasangan yang terpilih, kiri ke kanan tanpa overlap. |
| 7 | Urutan yang berubah → tracker baru | `apply_merge` memindai kata secara paralel dan mengembalikan indeks kata yang berubah. `update_pair_counts` memindai kata terdampak, menghapus pasangan terpilih, serta mencatat tetangga yang mengandung ID baru. Ia tidak menghitung ulang seluruh tetangga lama; heap ini bukan jaminan frekuensi persis dari penghitungan ulang penuh. |
| 8 | Kosakata final → artefak untuk model | Berhenti pada target kosakata atau ambang frekuensi. `vocab.txt` menentukan ID; `merges.txt` menyimpan pasangan; format biner menyimpan kosakata dan aturan. Checkpoint *trainer BPE* untuk meneruskan proses belajar berbeda dari berkas tokenizer yang diperlukan encoder. |

**Rumus hitungan awal:**

$$C(a,b)=\sum_w f(w)\sum_{i=1}^{n_w-1}\mathbf1[(w_i,w_{i+1})=(a,b)].$$

Contoh mini: korpus memiliki `ab` sebanyak 30 dan `aba` sebanyak 20. Awalnya `a` ber-ID 113 dan `b` 114 (ASCII 97 dan 98 ditambah 16). Maka $C(a,b)=50$ dan $C(b,a)=20$. Jika ini merge pertama tanpa seed, `ab` mendapat ID 272. Ketiga simbol `aba` berubah menjadi `[272,113]`. Seluruh contoh kini memakai $30\times1+20\times2=70$ token, dari semula $30\times2+20\times3=120$. Ini penghematan **token input**, bukan pengurangan jumlah karakter. Dengan target 49.152 ada hingga 48.880 slot di atas alfabet dasar.

## B. Memakai kosakata: encode dan decode

| Langkah | Aturan runtime | Contoh atau konsekuensi |
|---|---|---|
| Kenali marker | Pisahkan marker khusus yang dikenal sebagai satu ID; pola yang tidak dikenal tetap teks. `add_bos` dan `add_eos` diatur pemanggil. | `BOS=0`, `SYSTEM=1`, `USER=2`, `ASSISTANT=3`, `END=4`, `PAD=15`. Nama BOS dalam teks adalah `<\|endoftext\|>`, bukan END percakapan. |
| Prapemisahan | Encoder memakai pemisahan whitespace dan aturan satu spasi seperti trainer, tetapi tidak mengulang loop kelas aksara milik trainer. | Untuk `東京は2024`, trainer bisa memisahkan kanji, hiragana, dan masing-masing digit sebelum menghitung pasangan. Encoder bekerja pada kosakata jadi: jangan mengasumsikan urutan ID hanya dari batas-batas tersebut. |
| Batasi chunk | Pretoken panjang dipecah pada batas glyph alfabet byte dengan batas 512 **byte terenkode**; ekornya tetap diproses. | 512 ini bukan panjang konteks model atau jumlah karakter Jepang. Merge tidak melintasi batas chunk. |
| Longest match | Di tiap offset coba entri kosakata terpanjang, hingga 8 byte terenkode. Maju sejauh entri yang ditemukan. | Dalam contoh mini di atas, encoder dapat langsung mengambil `ab`, tanpa memulai lagi dari `[a,b]`. |
| Merge lanjutan | Pindai pasangan dikenal dari kiri ke kanan tanpa overlap; ulangi sampai tidak berubah. | Berbeda dari mencari satu pasangan ber-*rank* terendah secara global pada setiap putaran. Tokenizer GPT-2 generik bukan pengganti langsung. |
| Decode | Cari string tiap ID, gabungkan, balikkan alfabet byte ke byte mentah. `skip_special` menentukan apakah marker ikut. | Potongan yang berdiri sendiri belum tentu karakter Unicode utuh. Untuk membandingkan hasil, bandingkan gabungan byte atau deretan ID, bukan jumlah karakter per token. |

**Cara membaca kualitas tokenizer.** Untuk teks tetap, hitung `byte UTF-8 / jumlah ID isi` dan laporkan BOS/END secara konsisten. Dua tokenizer dapat sama-sama mendekode teks asli tetapi menghasilkan panjang atau ID berbeda. Untuk kompatibilitas checkpoint, kesamaan ID pada input yang sama lebih kuat daripada sekadar keberhasilan *round trip*.

**Kode:** [CLI pembuat](../../tools/train_bpe.cpp), [token khusus dan heap](../../bpe/bpe_tokenizer.h), [`train`, `pretokenize`, `encode_chunk`, `decode`](../../bpe/bpe_tokenizer.cpp), [resep v8](../../scripts/run_bpe_after_corpus.sh), [encoder pembanding Python](../../scripts/bpe_reference.py).

**Sumber primer:** Gage (1994), [A New Algorithm for Data Compression](https://jacobfilipp.com/DrDobbs/articles/CUJ/1994/9402/gage/gage.htm), memperkenalkan BPE; Sennrich, Haddow & Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/), menerapkannya untuk subword NLP. Ambang byte, tracker dan longest match di atas berasal dari kode proyek.
