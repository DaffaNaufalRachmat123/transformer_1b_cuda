# 04 · DPO: mengubah pasangan preferensi menjadi gradien

[Indeks](../ALGORITMA_END_TO_END.md) · Sebelumnya: [SFT](03-sft.md) · Berikutnya: [Inferensi](05-inferensi.md)

**Direct Preference Optimization (DPO) membandingkan dua jawaban pada prompt yang sama dengan sebuah model referensi.** Pertanyaannya bukan hanya “apakah chosen lebih mungkin?”, tetapi “apakah policy lebih memihak chosen daripada referensi?”. Stage 3 adalah pilihan eksplisit, bukan bagian otomatis dari default `pretrain,sft`.

## A. Data dan empat forward untuk penilaian

Contoh ilustratif satu baris preferensi:

```json
{"system":"Terjemahkan ke bahasa Inggris.","prompt":"何時ですか？","chosen":"What time is it?","rejected":"It is two o'clock."}
```

Rejected masih kalimat yang masuk akal, tetapi **menjawab** pertanyaan alih-alih **menerjemahkannya**. Label berasal dari data, bukan dari policy yang menghasilkan jawaban baru selama update.

| Langkah | Operasi | Detail proyek |
|---|---|---|
| 1 | Susun preferensi offline | Contoh builder juga membuat atribut fakta tertukar, kesalahan operator matematika dan kesalahan batas kode; memeriksa panjang dan relasi prefix sesuai resep. Ini pekerjaan builder, bukan fungsi loss. |
| 2 | Muat dua set bobot | Policy $\pi_\theta$ dan referensi $\pi_0$ secara default berawal dari checkpoint SFT yang sama. Referensi dibekukan; pengguna bisa memilih referensi lain. Tidak perlu reward model atau rollout PPO. |
| 3 | Format dua cabang | Awalan sama: `BOS SYSTEM instruksi USER prompt ASSISTANT`. Tambahkan chosen atau rejected, masing-masing diakhiri END. Field wajib prompt/chosen/rejected tidak boleh kosong. Bila satu cabang terlalu panjang, buang **keduanya** sebagai satu pasangan. File evaluasi dikecualikan. |
| 4 | Batch pasangan | Acak per epoch, bagi pasangan antar-rank. Panjang batch mempertimbangkan cabang terpanjang dari kedua sisi seluruh batch global, dibulatkan ke kelipatan 32 dengan batas konfigurasi. Padding tidak dihitung sebagai token jawaban. |
| 5 | Forward untuk skor | Hitung policy/chosen, policy/rejected, ref/chosen, ref/rejected. Untuk logits $z_t$, log-prob target adalah $z_t[y_t]-\mathrm{logsumexp}(z_t)$. Ambil hanya target jawaban termasuk END, bukan prompt. |
| 6 | Backward dan simpan | Setelah bobot gradien tiap pasangan diketahui, kode melakukan forward policy lagi pada chosen dan rejected untuk memperoleh cache backward masing-masing. Gabungkan gradien keduanya, all-reduce opsional, clip, AdamW. Jadi empat forward untuk **skor** bukan total semua forward satu update. |

## B. DPO asli dibanding implementasi

Definisikan $\ell_{\pi,t}$ sebagai log-prob token target saat prefix benar tersedia dan $n_y$ jumlah target aktif. Superskrip $+$ = chosen, $-$ = rejected. Semua logaritma natural.

| Besaran | Paper DPO | Proyek ini |
|---|---|---|
| Skor jawaban $s_\pi$ | $\sum_t\ell_{\pi,t}$: log-probabilitas urutan lengkap. | $\sum_t m_t\ell_{\pi,t}/n_y$: mean log-prob per token aktif, termasuk END. Jika dua jawaban memiliki mean sama tetapi panjang berbeda, skor proyek sama sedangkan skor jumlah berbeda. |
| Margin $d$ | $(s_\theta^+-s_0^+)-(s_\theta^--s_0^-)$ | Bentuk sama, memakai definisi skor proyek. |
| Loss per pasangan | $-\ln\sigma(\beta d)$ | $c=\mathrm{clip}(d,-M,M)$, $L=\mathrm{softplus}(-\beta c)=\ln(1+e^{-\beta c})$. Dirata-ratakan atas **pasangan**, bukan semua token dalam batch. |
| Gradien | Turunan logistik sesuai skor urutan. | Koefisien gradien CE per token: chosen $+a/n_+$, rejected $-a/n_-$, dengan $a=\beta\sigma(-\beta c)\mathbf1[d<M]/B$. Tanda ini untuk **CE**, bukan untuk log-prob. Referensi tidak menerima gradien. |

**Contoh lengkap, satu pasangan.** Policy memberi mean −0,7 (chosen) dan −1,4 (rejected); referensi −0,9 dan −1,1. Maka keuntungan relatif chosen adalah $+0.2$, rejected $-0.3$, sehingga $d=0.5$. Dengan $\beta=0.1,M=4$, loss $=\ln(1+e^{-0.05})=0.66846$. Jika $n_+=2,n_-=4,B=1$, maka $a\approx0.04875$; pengali CE per token chosen $\approx+0.02438$, rejected $\approx-0.01219$. Pembagian berbeda memastikan jawaban panjang tidak mendapat gradien total lebih besar **hanya** karena jumlah baris CE lebih banyak. Ini tidak menjamin kedua norm gradien parameternya sama.

## C. Membaca angka log tanpa salah menafsirkan

| Margin mentah (default $\beta=0.1, M=4$) | Loss tercatat | Apa yang terjadi pada update? |
|---:|---:|---|
| −5 | 0,91302 | Forward memakai −4. Gradien **tetap aktif**; pasangan sangat kalah masih didorong memperbaiki preferensi. |
| 0 | 0,69315 | Bila bobot policy sama dengan referensi, semua pasangan mulai di sini. Gradien tidak nol; tanpa sinyal ini policy tidak akan bergerak. |
| +0,5 | 0,66846 | Preferensi relatif bergerak ke arah chosen. Ini tidak mengharuskan policy menganggap chosen pasti benar. |
| +4 atau lebih | 0,51302 | Pada $d\ge4$ gradien pasangan nol. Loss tercatat bukan nol meskipun pasangan sudah tidak mendorong update. |

Dengan demikian menerapkan `loss = softplus(-beta * clamp(d))` di autograd biasa akan memberi gradien nol **juga** di bawah −4, berbeda dari kode proyek. Sebaliknya, turunnya loss tidak membuktikan akurasi fakta meningkat: ia mengukur preferensi relatif pada pasangan yang dinilai.

**Default launcher:** 4 pasangan/rank, panjang maksimum 1.024, 1 epoch, peak LR $5\times10^{-6}$, warmup 50 langkah, clip 1; pemeriksaan VRAM dapat mengurangi batch. Jadwal warmup linear lalu cosine ber-floor 10% sama dengan [SFT](03-sft.md). Weight decay matriks 0,005, gain norm nol. Hasilnya `ckpt_dpo_final.safetensors`; pada inferensi hanya policy yang dibutuhkan.

**Kode:** [builder pasangan](../../scripts/build_dpo_ceiling.py), [launcher](../../scripts/train_pipeline.py), [`masked_log_probs_batch`](../../cuda/cuda_ops.cu), [stage 3: `raw_m`, `sig_neg`, `wc`, `wr`, serta dua backward](../../transformer/train_cuda_unified.cu).

**Paper asli:** Rafailov et al. (2023), [Direct Preference Optimization: Your Language Model Is Secretly a Reward Model](https://arxiv.org/abs/2305.18290), khususnya objective DPO pada persamaan (7). Optimizer: [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). Mean per token, margin maksimum, dan gate gradien asimetris berasal dari proyek.
