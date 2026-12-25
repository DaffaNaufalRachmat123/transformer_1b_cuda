# 05 · Inferensi: dari prompt ke token terakhir

[Indeks](../ALGORITMA_END_TO_END.md) · Sebelumnya: [DPO](04-dpo.md)

**Saat inferensi bobot tetap.** Yang berubah di setiap langkah adalah posisi, KV cache, jendela token keluaran, dan teks yang sudah diterbitkan. Model SFT maupun DPO dapat digunakan sendiri; tidak ada model referensi, loss, atau backward. Di bawah ini jalur utama adalah CLI native `infer`.

## A. Persiapan dan prefill

| Urutan | Operasi | Apa yang ada sesudah langkah ini? |
|---|---|---|
| 1 | Muat config, tokenizer, dan checkpoint | Engine CPU membaca tensor `.safetensors` ke `float`, termasuk embedding, 9 tensor per blok, dan gain norm akhir. Untuk 24 blok: $1+24\times9+1=218$ tensor. Siapkan tabel sin/cos RoPE dan cache per layer. |
| 2 | Bentuk prompt | Mode raw menerima teks apa adanya; `--chat_format` menambahkan marker percakapan sesuai konfigurasi. Prompt instruksi berakhir di `ASSISTANT`, bukan END. Tambahkan BOS satu kali secara default. Gunakan [BPE proyek](01-bpe.md) agar ID sesuai checkpoint. |
| 3 | Reset dan prefill | Untuk $P$ ID prompt, `forward_one_token` dipanggil pada posisi $0,\dots,P-1$. K/V setiap posisi masuk cache. **Logits di posisi $P-1$ memprediksi token jawaban pertama.** CLI tidak membutuhkan token PAD sebagai pemicu awal. |
| 4 | Jalankan decoder per posisi | Lookup embedding, lalu per blok: RMSNorm → Q/K/V → rotasi Q/K → attention ke posisi $0..t$ → proyeksi/residual → RMSNorm → SwiGLU/residual. Setelah 24 blok: $z=\mathrm{RMSNorm}(h)E^\top$. Detail matriks ada di [pre-training](02-pre-training.md). |

**Apa persisnya yang di-cache?** Pada tiap posisi dan layer, simpan **K sesudah RoPE** dan V, masing-masing sepanjang $5\times64=320$. Q tidak disimpan: langkah berikut memiliki query sendiri. Untuk query kepala $h$, ambil kepala KV $\lfloor h/4\rfloor$. Hitung $s_j=Q'_t\cdot K'_j/8$ untuk setiap posisi $j\le t$, lalu $o=\sum_j\mathrm{softmax}(s)_jV_j$. Softmax native mengurangi skor maksimum sebelum eksponensiasi. Cache menghindari menghitung ulang proyeksi prefix; attention pada satu langkah tetap harus membaca key/value prefix, sehingga biaya attention langkah itu tumbuh linear terhadap panjang konteks.

| Besaran cache native (satu urutan) | Perhitungan | Nilai |
|---|---|---:|
| Elemen untuk satu posisi semua layer | $2\times24\times5\times64$ | 15.360 float |
| Byte untuk satu posisi | $15.360\times4$ | 60 KiB |
| Kapasitas teralokasi untuk 2.048 posisi | $2.048\times60$ KiB | 120 MiB |
| Jika menyimpan 20 kepala KV dengan dimensi sama | $120\times(20/5)$ MiB | 480 MiB (pembanding) |

Angka ini hanya K/V; tidak mencakup bobot, logits, tabel RoPE atau scratch buffer. Engine mengalokasikan kapasitas maksimum saat load, walaupun prompt pendek menggunakan lebih sedikit posisi.

## B. Keputusan token: urutan operasi berpengaruh

| Langkah | Rumus atau aturan | Default dan konsekuensi |
|---|---|---|
| 1. Hitung repetisi | Hitung frekuensi $c_i$ dari token **keluaran** yang masih berada di jendela. Jika penalti diaktifkan dan $c_i>0$, $r_i=r_0+0.2(c_i-1)$. Untuk $z_i>0$ gunakan $z'_i=z_i/r_i$; selain itu $z'_i=z_i r_i$. | $r_0=1.3$, jendela 64. Prompt tidak diisikan ke jendela; token pertama belum mendapat penalti. Contoh logit 3 yang muncul dua kali menjadi 2; logit −3 menjadi −4,5. Keduanya menurunkan peringkat relatif token itu. |
| 2. Hard block bila dipilih | Untuk token nonkhusus (ID ≥16) yang mencapai ambang, atau token terakhir yang langsung berulang, tetapkan logit sangat negatif. | `--hard_block N` nonaktif secara default. Berbeda dari penalti: token dapat dilarang alih-alih sekadar diturunkan skornya. |
| 3a. Greedy | Bila $\tau\le0$, pilih $i^*=\arg\max_i z'_i$. | **Default native**. Tidak perlu menghitung softmax atau undian. Logit asli tertinggi belum tentu menang setelah penalti. |
| 3b. Temperatur | Bila $\tau>0$, $q_i=\exp((z'_i-m)/\tau)/\sum_j\exp((z'_j-m)/\tau)$ dengan $m=\max_i z'_i$. | Temperatur kecil menajamkan distribusi; `/sample` mengatur 0,8. Opsi `--show_probs` pada jalur sampling menampilkan probabilitas sebelum top-k/top-p, bukan distribusi undian terakhir. |
| 4. Top-k | Simpan $k$ kandidat dengan probabilitas terbesar, nolkan lainnya, normalisasi ulang. | Default $k=50$ ketika sampling. Langkah ini membatasi jumlah kandidat, bukan massa probabilitas tertentu. |
| 5. Top-p | Urutkan probabilitas hasil top-k menurun; simpan prefix terkecil dengan jumlah $\ge p$. **Pertahankan token yang melintasi ambang** lalu normalisasi ulang. | Default $p=0.9$. Jika token pertama sudah melampaui ambang, token tersebut tetap ada dan menjadi satu-satunya kandidat. |
| 6. Undi | Pilih token menggunakan distribusi kategorikal melalui jumlah kumulatif dan bilangan acak uniform. Bila seluruh massa tersaring, fallback ke greedy pada logits terkoreksi. | Baru pada langkah ini jalur sampling menentukan token. |
| 7. Berhenti atau teruskan | Jika token adalah END, berhenti tanpa mencetaknya. Jika bukan, keluarkan byte token, perbarui jendela repetisi, jalankan forward pada posisi berikut, ulangi. | Batas default 200 token baru. Satu token dapat berisi sebagian karakter. Cache direset per generasi; riwayat REPL hanya berpengaruh bila dimasukkan dalam prompt. |

**Contoh undian.** Setelah temperatur, misalkan A/B/C/D berprobabilitas 0,50/0,25/0,15/0,10. Dengan $k=3$, A/B/C menjadi $5/9,5/18,1/6$. Dengan $p=0.80$, A saja belum cukup, tetapi A+B sudah $5/6$. Setelah renormalisasi, A=2/3 dan B=1/3. Untuk interval CDF urutan A lalu B, undian 0,70 memilih B. Greedy pada logits yang menghasilkan urutan tersebut memilih A.

## C. Jejak posisi: bedakan token yang dipilih dan yang sudah masuk cache

| Saat | Cache sudah berisi | Keputusan |
|---|---|---|
| Setelah prefill tiga token prompt | Posisi 0, 1, 2 | Logits posisi 2 memilih token `A`. |
| Setelah `A` diterbitkan dan diproses | Posisi 0–3 | Logits posisi 3 memilih `B`; jendela repetisi sudah mengandung `A`. |
| Setelah `B` diterbitkan dan diproses | Posisi 0–4 | Jika logits memilih END, loop berhenti. END tidak dicetak atau ditambahkan ke cache oleh loop ini. |

Loop native membatasi jumlah token baru tetapi tidak mengecek kapasitas KV/RoPE di setiap langkah. Jaga $P+\text{max_tokens}\le\text{max_seq_len}$. Ini menghitung **ID setelah formatting dan BOS**, bukan jumlah karakter prompt. Dengan kapasitas 2.048 dan prompt 1.900 ID, batas konservatifnya 148 token baru.

## D. Perbedaan jalur native dan GGUF

| Aspek | Native `infer` | `llama_runner` dalam proyek |
|---|---|---|
| Input | Teks → BPE proyek di CLI. | ID sudah di-encode di luar runner; jangan gantikan encoder dengan GPT-2 generik. |
| Bobot | `.safetensors`; CPU memuat ke float. | GGUF via llama.cpp. Konverter mentransposisikan matriks linear dan memetakan `w3 → ffn_gate`, `w1 → ffn_up` supaya SiLU tetap mengenai `w3`. GGUF sendiri bukan nama metode kuantisasi. |
| Prefill dan pemilihan | Prefill token demi token; greedy terpenalti atau sampling. | Prefill dalam satu batch; pilih argmax **logits mentah**. Jadi default keduanya tidak menyiratkan urutan keluaran identik. |
| Akhir | END atau batas token baru; pemanggil menjaga kapasitas konteks. | EOG (kecuali dinonaktifkan), batas prediksi/konteks; prompt sepanjang konteks atau lebih dipotong menjadi `n_ctx-1`. |

Untuk memeriksa perbedaan keluaran, mulai dengan **ID prompt identik**, checkpoint yang sesuai, native greedy dengan `--rep_penalty 1`, lalu bandingkan token pertama. Jika token pertama cocok tetapi kemudian menyimpang, bandingkan posisi per posisi sebelum membandingkan teks akhir; satu token berbeda akan mengubah semua prefix sesudahnya.

**Kode:** [CLI dan sampling native](../../tools/infer.cpp), [load, cache dan forward CPU](../../transformer/transformer.cpp), [konverter GGUF](../../scripts/convert_to_gguf.py), [runner llama.cpp](../../tools/llama_runner.cpp).

**Sumber primer:** [Transformer](https://arxiv.org/abs/1706.03762) untuk perhatian; Shazeer, [Fast Transformer Decoding](https://arxiv.org/abs/1911.02150) untuk decoding inkremental dan bandwidth KV; [GQA](https://arxiv.org/abs/2305.13245) untuk kelompok kepala; [CTRL](https://arxiv.org/abs/1909.05858) untuk penalti repetisi dasar; Fan et al., [Hierarchical Neural Story Generation](https://aclanthology.org/P18-1082/) untuk top-k; Holtzman et al., [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) untuk nucleus sampling. Jendela, hard block, dan koefisien tambahan menurut frekuensi adalah aturan proyek.
