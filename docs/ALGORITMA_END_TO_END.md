# Dari korpus ke jawaban: algoritma Transformer 500M CUDA

## Indeks panduan per tahap

| Urutan baca | Pertanyaan yang dijawab | Hasil tahap |
|---|---|---|
| [01 · BPE](algoritma/01-bpe.md) | Bagaimana byte, spasi, digit, dan teks Jepang menjadi ID? Mengapa aturan training dan encoding berbeda? | Kosakata, tabel merge, deretan ID |
| [02 · Pre-training](algoritma/02-pre-training.md) | Bagaimana dokumen diambil, dipadatkan, diprediksi, lalu dipakai menghitung gradien bagi 491.582.720 parameter? | Checkpoint model dasar |
| [03 · SFT](algoritma/03-sft.md) | Posisi mana yang belajar memulai dan mengakhiri jawaban? Bagaimana padding dan DDP memengaruhi rata-rata loss? | Checkpoint instruksi |
| [04 · DPO](algoritma/04-dpo.md) | Bagaimana empat skor menghasilkan satu preferensi? Kapan loss datar tetapi gradien masih mengalir? | Checkpoint policy preferensi |
| [05 · Inferensi](algoritma/05-inferensi.md) | Bagaimana prompt mengisi cache, token dipilih dan diterbitkan, serta apa yang berbeda pada GGUF? | Teks keluaran |

Di bawah ini tersedia versi lintas tahap beserta daftar paper gabungan. Di setiap panduan, contoh angka adalah ilustrasi kecuali dinyatakan sebagai konfigurasi atau hasil perhitungan dari dimensi model.

**Alur:** korpus → tokenizer dan batch → pre-training (prediksi token berikutnya) → SFT (prediksi token jawaban demonstrasi) → DPO opsional (preferensi antara dua jawaban) → inferensi (hasilkan satu token, tambahkan ke konteks, ulangi). Ketiga tahap training menggunakan **decoder kausal yang sama**. Yang berubah adalah data, posisi yang menyumbang loss, dan cara menghitung gradien. Saat inferensi bobot tetap; yang bertambah adalah cache dan teks keluaran.

Dokumen ini membaca jalur eksekusi [pipeline Python](../scripts/train_pipeline.py), [trainer pre-training](../transformer/train_cuda.cu), [trainer SFT/DPO](../transformer/train_cuda_unified.cu), dan [CLI inferensi](../tools/infer.cpp). Ini adalah spesifikasi berdasarkan kode, bukan klaim bahwa suatu checkpoint tertentu telah menyelesaikan semua tahap. Pipeline default hanya `pretrain,sft`; untuk urutan lengkap, pilihan tahapnya `--stages pretrain,sft,dpo`. Builder data dapat dijalankan terpisah. Tahap phone dan RL dengan verifier adalah jalur lain, bukan langkah di dalam DPO.

## 1. Model dan arti simbol

| Simbol | Arti | Konfigurasi bawaan pipeline |
|---|---|---:|
| $V,D,L$ | Ukuran kosakata, lebar hidden, jumlah blok | 49.152; 1.280; 24 |
| $H_q,H_{kv},d_h$ | Jumlah kepala query, kepala key/value, lebar satu kepala | 20; 5; 64 |
| $F, S_{max}$ | Lebar feed-forward, kapasitas konteks model | 3.584; 2.048 |
| $E,\theta_R$ | Matriks embedding sekaligus proyeksi keluaran; basis frekuensi RoPE | $E\in\mathbb R^{49152\times1280}$; 500.000 |
| BOS, END, PAD | Awal dokumen, akhir jawaban/dokumen, pengisi batch | 0; 4; 15 |

Sumber: [config_500m.json](../config_500m.json); [config_492m.json](../config_492m.json) mempunyai dimensi yang sama. Dengan $K=H_{kv}d_h=320$, jumlah parameter terlatih adalah $VD+L(2D^2+2DK+3DF+2D)+D=491.582.720$. Dua suku $D$ per blok adalah gain RMSNorm, dan $D$ terakhir adalah gain norm keluaran. Embedding dihitung sekali. Di bawah, $B$ adalah ukuran batch lokal, $S$ panjang urutan aktual, $m_t$ mask loss, $z_t$ logits, dan $p_t=\mathrm{softmax}(z_t)$. Nomor dalam kolom terakhir merujuk ke sumber primer di akhir; **lokal** berarti keputusan implementasi proyek.

## 2. Sebelum training: dokumen → ID token → batch

| Urutan | Algoritma dan kegunaan | Rumus atau aturan implementasi | Asal |
|---|---|---|---|
| 1. Susun korpus | Contoh resep `build_pretrain_corpus.py`: rekonstruksi dokumen menurut sumber (baris, kelompok paragraf, atau file kode), pertahankan newline, filter kualitas per domain, batasi anggaran sumber. | Terima dokumen jika lolos predikat domain dan kuota. Filter antara lain mendeteksi boilerplate serta pengulangan kata/karakter. Penanda antardokumen di file adalah satu baris `<\|endoftext\|>`. | Lokal |
| 2. Dedup pada resep ini | Bloom filter membatasi memori. Dokumen pertama dengan tanda tangan baru disimpan. Bucket `mixed` dikecualikan karena ada pengulangan yang disengaja. | Ambil 1.536 karakter awal → NFKC, lowercase, rapikan tanda baca/spasi → ambil sampai 1.024 karakter → BLAKE2b. Uji bit $b_i=(h_1+i h_2)\bmod M$ untuk $i=0,\dots,k-1$. Semua bit sudah terisi berarti *dianggap* pernah terlihat: ada kemungkinan positif palsu. | [1], kunci lokal |
| 3. Latih BPE bila membuat kosakata | Mulai dari 256 byte + 16 token khusus. Hitung frekuensi pasangan bertetangga, buat token baru, perbarui hitungan pada kata terdampak. | $(a,b)=\arg\max C(a,b)$, ganti pasangan dengan $a\Vert b$; berhenti pada target kosakata atau ambang frekuensi pasangan. Trainer model biasanya **memuat** tokenizer yang sudah dibuat. | [2,3] |
| 4. Encode saat training maupun inferensi | Kenali token khusus sebagai satu ID. Prapemisahan memakai byte whitespace ASCII; satu spasi terakhir dapat menempel ke kata berikutnya. Byte UTF-8 dipetakan ke alfabet byte reversibel. | `encode_chunk` mencocokkan entri kosakata terpanjang hingga **8 byte terenkode**, lalu berulang kali menggabungkan pasangan yang dikenal, kiri ke kanan, tanpa tumpang tindih, hingga stabil. Pretoken panjang dipecah per maks. 512 byte terenkode pada batas glyph. **Ini bukan encoder BPE yang memilih rank merge minimum pada setiap langkah.** | [2,3] untuk keluarga metode; encoder lokal |
| 5. Pilih file pre-training | Sampling acak berbobot menurut bucket lalu ukuran file dalam bucket; tidak membaca seluruh korpus berurutan per epoch. | $w_f=w_{b(f)}\,\mathrm{bytes}(f)/\sum_{j\in b(f)}\mathrm{bytes}(j)$, $P(f)=w_f/\sum_jw_j$. Misalnya EN/JA saja: 55/45. Dengan code+math tanpa ID, bobot EN/JA/code/math/mixed: 27/30/19/15/9 sebelum normalisasi atas bucket yang ada. | Lokal |
| 6. Packing dan mixing | Mulai baca dari offset acak, sinkronkan batas dokumen jika format memakai separator. Dokumen/chunk di-encode dengan BOS dan END, lalu digabung. | Aliran `BOS A END BOS B END …` dipotong menjadi blok $S$ tanpa menambah separator kedua. Acak urutan blok dalam shard; lakukan prefetch dan ambil sampel bergiliran dari shard aktif dengan offset awal berbeda. Mask attention tetap kausal di dalam blok, tidak direset di batas dokumen. | Lokal |

Kode: [builder korpus](../scripts/build_pretrain_corpus.py), [trainer/encoder BPE](../bpe/bpe_tokenizer.cpp), [distribusi bucket](../transformer/pretrain_dataset.h), [sampling dan packer](../transformer/pretrain_dataset.cpp). Resep korpus, campuran bahasa, dan kosakata bisa diganti; angka campuran bukan hasil pengukuran suatu run.

### Tabel BPE: belajar kosakata dan memakai kosakata

| Langkah | Input → output | Operasi aktual dan alasan |
|---|---|---|
| B1. Pilih sumber | Korpus per domain → sampel byte | `train_bpe` dapat memberi anggaran per sumber, dibagi per file. Contoh **resep v8** memberi JA/EN/code/math 2.000/1.300/1.100/600 MiB dan mengabaikan `mixed` agar template yang diulang tidak mendominasi. Ini bukan bukti bahwa tokenizer v9 dilatih dengan rasio yang sama. |
| B2. Inisialisasi | Alfabet → 272 ID dasar | ID 0–15 untuk token khusus; byte bernilai $b$ mendapat ID $16+b$. Karena basisnya byte, kata baru tetap dapat direpresentasikan tanpa satu entri per kata. |
| B3. Pretokenisasi dan histogram | Teks → pasangan `(pretoken, frekuensi)` | Pisahkan run whitespace dari non-whitespace; spasi terakhir sebelum kata dapat melekat ke kata. Di trainer, pretoken dengan frekuensi di bawah `min_freq` tidak dipakai untuk belajar merge. Ini tidak membuat pretoken tersebut ilegal saat encode. |
| B4. Hitung pasangan awal | Pretoken berbobot → kandidat merge | $C(a,b)=\sum_w f(w)\sum_i\mathbf1[(w_i,w_{i+1})=(a,b)]$. Misalnya `ab` muncul 30 kali dan `aba` 20 kali: $C(a,b)=50$, $C(b,a)=20$. Ambang pasangan berbeda: misalnya 10 untuk kelas byte CJK tertentu, 25 untuk huruf ASCII, 20 untuk digit/tanda kode tertentu. Ini heuristik byte, bukan deteksi bahasa. |
| B5. Pilih dan terapkan merge | Dua ID → satu ID baru | Setelah seed merge jika disediakan, pilih entri terbesar yang valid dari max-heap; buang entri yang tidak cocok lagi dengan hitungan tracker. Ganti pasangan tanpa overlap. Pada contoh B4, `aba` menjadi `[ab,a]` bila `ab` terpilih. |
| B6. Perbarui tracker | Kata terdampak → kandidat berikutnya | Implementasi menghapus kandidat terpilih dan mencatat pasangan baru yang menyentuh ID baru. `update_pair_counts` tidak menghitung ulang semua pasangan ataupun mengurangi semua tetangga lama; `argmax` selanjutnya adalah atas **tracker proyek**, tidak dijamin sama dengan menghitung ulang seluruh frekuensi persis setiap putaran. |
| B7. Simpan tokenizer | ID dan aturan → `vocab.txt`, `merges.txt`, atau berkas biner | Berhenti pada ukuran target atau ambang. Untuk target 49.152 ada paling banyak $49.152-272=48.880$ slot tambahan. Nomor ID menentukan baris embedding; tokenizer berukuran sama belum tentu kompatibel dengan checkpoint. |
| B8. Encode runtime | Teks baru → ID | Pisahkan marker khusus yang dikenal; marker yang tidak dikenal tetap teks. Setelah pemetaan byte dan pemotongan chunk, lakukan longest match hingga 8 byte terenkode, lalu merge kiri-ke-kanan sampai stabil. Tidak ada penghitungan frekuensi. |
| B9. Decode | ID → potongan byte → teks | Ambil string tiap ID, gabungkan, balik pemetaan alfabet byte. `skip_special` menentukan apakah marker khusus dilewati. Satu ID belum tentu satu karakter Unicode; karakter dapat baru lengkap setelah potongan byte berikutnya keluar. |

**Perbedaan yang memengaruhi bahasa Jepang dan angka:** `BPETrainer::pretokenize` juga memisahkan perubahan kelas aksara (misalnya kanji → hiragana), mengisolasi digit dan tanda baca CJK, serta memutus run setelah mencapai sekitar 48 byte mentah. `BPEEncoder::pretokenize` di jalur runtime mempertahankan aturan whitespace tetapi tidak menjalankan loop pemisahan kelas aksara itu. Jadi aturan belajar merge tidak identik dengan aturan encode prompt.

Kode: [CLI tokenizer](../tools/train_bpe.cpp), [token khusus dan heap](../bpe/bpe_tokenizer.h), [trainer, encoder dan decoder](../bpe/bpe_tokenizer.cpp), [contoh resep v8](../scripts/run_bpe_after_corpus.sh). Dasar ilmiah: [2,3]; threshold, tracker, dan longest match adalah detail proyek.

## 3. Forward bersama: satu blok decoder, diulang 24 kali

| Urutan | Operasi | Rumus | Asal |
|---|---|---|---|
| 1 | Lookup embedding | Untuk ID $x_t$, $h_t^{(0)}=E[x_t,:]$. Tidak menambahkan embedding posisi absolut; posisi masuk pada Q/K. | [4,5] |
| 2 | Pre-RMSNorm perhatian | $u=N(h;\gamma_a)=\gamma_a\odot h/\sqrt{D^{-1}\sum_i h_i^2+10^{-6}}$. Tidak mengurangi mean. | [6] |
| 3 | Proyeksi linear | $Q=uW_q,\ K=uW_k,\ V_a=uW_v$. Dimensi keluaran: 1.280, 320, 320. $V_a$ adalah **value**, bukan ukuran kosakata. | [4,7] |
| 4 | Posisi rotari, hanya Q dan K | $\phi_{tj}=t/\theta_R^{2j/d_h}$. Pada pasangan kanal bersebelahan $(a,b)$, hasilnya $(a\cos\phi-b\sin\phi,\ a\sin\phi+b\cos\phi)$. | [8] |
| 5 | Grouped-query causal attention | Kepala query $h$ memakai kepala KV $g=\lfloor h/4\rfloor$. Untuk $j\le t$, $s_j=Q'_{t,h}\cdot K'_{j,g}/\sqrt{64}$; $o_{t,h}=\sum_{j\le t}\mathrm{softmax}(s)_j V_{a,j,g}$. Token masa depan tidak ikut penyebut. | [4,7] |
| 6 | Softmax online, kernel training CUDA | Sambil memindai key, perbarui $m'=\max(m,s_j)$, $c=e^{m-m'}$, $u_j=e^{s_j-m'}$, $d'=cd+u_j$, $a'=ca+u_j V_j$. Hasil $a/d$; simpan $m+\log d$ untuk backward. Satu warp menangani satu baris query; tidak perlu menyimpan seluruh matriks probabilitas. | [9]; kernel lokal |
| 7 | Proyeksi perhatian + residual | $r=h+\mathrm{concat}_h(o_h)W_o$. | [4,10] |
| 8 | Pre-RMSNorm kedua + SwiGLU | $v=N(r;\gamma_f)$, $G=vW_1$, $U=vW_3$, $f=G\odot\mathrm{SiLU}(U)$, dengan $\mathrm{SiLU}(u)=u\sigma(u)$. **SiLU diterapkan pada `w3`**, walaupun `w1` bernama `gate` di checkpoint. | [6,11] |
| 9 | Turunkan dimensi dan tambahkan residual | $h^{(l+1)}=r+fW_2$, proyeksi $3584\to1280$. Kembali ke langkah 2 untuk blok berikutnya. | [4,10,11] |
| 10 | Norm terakhir, logits dan distribusi | $H=N(h^{(L)};\gamma_{akhir})$, $z=HE^\top$, $p_i=e^{z_i-\max z}/\sum_j e^{z_j-\max z}$. Karena *weight tying*, tidak ada matriks LM head kedua. | [5,12] |

Implementasi: [forward/backward CUDA](../transformer/train_step.cuh), [kernel attention](../cuda/attn_kernels.cuh), [kernel SwiGLU](../cuda/cuda_kernels.cu), [forward CPU per token](../transformer/transformer.cpp). Softmax online adalah cara menghitung attention yang sama, bukan objective baru atau bukti pemakaian pustaka FlashAttention.

## 4. Pre-training: belajar distribusi bahasa, kode, dan matematika

| Urutan | Algoritma | Rumus atau perilaku | Asal |
|---|---|---|---|
| 1 | Inisialisasi model baru atau resume | Seed 42. $E\sim\mathcal N(0,0.02^2)$; bobot proyeksi bersimpangan baku $1/\sqrt{\mathrm{fan\_in}}$; gain norm = 1. Resume memuat bobot, state langkah/token, serta state optimizer jika tersedia. | Lokal |
| 2 | Teacher forcing dan shift target | Masukkan token asli, target $y_t=x_{t+1}$. $m_t=1$ jika input dan target bukan PAD dan $t<S-1$; posisi terakhir mask 0. Maksimal $B(S-1)$ prediksi per batch, bukan $BS$. `compute_phases` menetapkan satu panjang urutan per run. | [5] |
| 3 | Forward lalu negative log-likelihood | $L_{PT}=-\sum_{b,t}m_{bt}\log p_{bt,y_{bt}}/N$, $N=\sum_{bt}m_{bt}$. Ini memaksimalkan peluang token aktual dari prefix aktual. Perplexity yang bersesuaian adalah $e^{L_{PT}}$. | [5] |
| 4 | Backpropagation manual | $\partial L/\partial z_{ti}=m_t(p_{ti}-\mathbf1[i=y_t])/N$. Dari head: $dH=dZ E$, $dE_{out}=dZ^\top H$. Mundur melalui norm akhir, FFN, residual, attention, RoPE, QKV dan embedding. Dua jalur embedding dijumlah: $dE=dE_{out}+\mathrm{scatterAdd}(x,dh^{(0)})$. | [12,13] |
| 5 | Mixed precision dan loss scaling | Forward dan banyak gradien FP16; bobot master serta momen optimizer FP32. Kalikan gradien loss dengan skala $s$ sebelum backward dan lakukan unscale sebelum clipping. Pretrainer mulai pada 4.096 di launcher, menurunkan skala saat overflow dan menaikkannya setelah 2.000 langkah bersih. | [14] + pengendali lokal |
| 6 | Data parallel opsional dan global-norm clip | All-reduce/average atas rank bila DDP aktif. Untuk gradien $g$, jika norm melebihi $C$, gunakan $g\gets g\,C/(\sqrt{\sum_i g_i^2}+10^{-6})$. | [15] untuk clipping |
| 7 | Warmup lalu cosine **berdasarkan token** | Untuk anggaran $T$, $W=\min(\lfloor T/100\rfloor,20\,000\,000)$. Sebelum $W$: $\eta=\eta_{max}n/W$. Setelahnya: $\eta=\eta_{min}+(\eta_{max}-\eta_{min})(1+\cos(\pi q))/2$, $q=\mathrm{clip}((n-W)/(T-W),0,1)$, $\eta_{min}=0.1\eta_{max}$. | [16] untuk komponen cosine; tanpa restart periodik |
| 8 | Pengendali stabilitas | EMA loss $e\gets\rho e+(1-\rho)L$. Salah satu pemicu skip: setelah langkah 10, $L>1.4e$ **dan** $L>5.5$; nilai non-finite juga diperiksa. `light` bawaan; `legacy` dapat mengubah LR berdasarkan drift loss; `adaptive` berdasarkan EMA norm gradien dan tren loss. Ada ramp pendek saat resume. | Lokal |
| 9 | AdamW dan checkpoint | Terapkan update di bawah pada langkah yang diterima, lanjutkan sampai anggaran selesai atau dihentikan; simpan bobot `.safetensors` dan state resume. Evaluasi milestone opsional terpisah dari gradien training. | [17,18] |

**Contoh satu blok pre-training.** Misalkan token `[BOS, A, B, END, PAD]`. Target aktif `A`, `B`, `END` mempunyai probabilitas hipotetis 0,5; 0,25; 0,8. Maka $N=3$, $L=-\ln(0.5\times0.25\times0.8)/3=0.7675$ nat dan perplexity $=2.1544$. Posisi END tidak dilatih untuk memprediksi PAD. Jika sesudah END justru ada BOS dokumen berikutnya dalam blok yang sama, transisi END → BOS ikut dilatih. Dengan default $B=7,S=512$, bentuk embedding $[7,512,1280]$, Q $[7,512,20,64]$, K/V masing-masing $[7,512,5,64]$, dan logits $[3584,49152]$ sebelum CE. Banyak baris logits berbeda dari banyak target aktif.

**Update AdamW yang dipakai ketiga trainer** (operasi elemen per elemen, $k$ indeks update yang diberikan trainer):

$$m_k=\beta_1m_{k-1}+(1-\beta_1)g,\qquad v_k=\beta_2v_{k-1}+(1-\beta_2)g^2$$

$$\hat m=m_k/(1-\beta_1^k),\quad \hat v=v_k/(1-\beta_2^k),\quad w\gets (1-\eta\lambda)w-\eta\hat m/(\sqrt{\hat v}+\epsilon).$$

$\beta_1=0.9$, $\beta_2=0.95$, $\epsilon=10^{-8}$. Decay terpisah dari gradien loss; untuk gain RMSNorm, $\lambda=0$. Kode: [CE dan gradien embedding](../cuda/ce_embed_kernels.cuh), [optimizer fused](../cuda/cuda_kernels.cu), [loop pre-training](../transformer/train_cuda.cu).

## 5. SFT: belajar menjawab demonstrasi

| Urutan | Algoritma | Rumus atau perilaku | Asal |
|---|---|---|---|
| 1 | Muat bobot pre-training dan chat demonstrasi | Stage 2 membaca field `text` di JSONL. Urutan lazim: `BOS SYSTEM instruksi USER soal ASSISTANT jawaban END`. Tambah END hanya jika belum ada. Lewati file eval/test/holdout, contoh terlalu panjang atau tanpa mask/END yang diperlukan. | [19] + format lokal |
| 2 | Acak dan bentuk batch | Shuffle per epoch (seed $42+\mathrm{epoch}$). Untuk panjang terbesar $n$ dalam batch global: $S=\min(S_{cfg},32\lceil\max(64,n+1)/32\rceil)$. Pad di kanan; DDP memberi setiap rank irisan berbeda dari permutasi yang sama. | Lokal |
| 3 | Assistant-only loss mask | Mask berada pada posisi **prediktor**. Untuk `USER soal ASSISTANT A B END`, mask berturut-turut `0 0 1 1 1 0`. Tiga target aktif adalah `A`, `B`, `END`. Prompt tetap memengaruhi jawaban melalui attention. | [19] untuk SFT; mask lokal |
| 4 | Masked CE + full fine-tuning | $L_{SFT}=-\sum m_t\log p_\theta(y_t\mid x_{\le t})/\sum m_t$. Rata-rata atas token jawaban aktif pada batch lokal; backward, average antar-rank bila DDP, clip, lalu AdamW **seluruh model**. | [13,17–19] |
| 5 | Jadwal per langkah dan hasil | Pada indeks langkah $k$ mulai 0, warmup $\eta=\eta_{max}\min(1,(k+1)/W)$. Setelahnya $\eta=\eta_{max}\max(0.1,(1+\cos(\pi q))/2)$, $q=\mathrm{clip}((k-W)/(K-W),0,1)$ untuk $K>W$. Simpan `ckpt_sft_final.safetensors`. | [16] + aturan lokal |

Implementasi: [`build_assistant_mask`, `load_sft_data`, `train_step_ce`, `sched_lr` dan stage 2](../transformer/train_cuda_unified.cu). Perhatikan bahwa **floor** LR post-training berbeda dari cosine pre-training yang menginterpolasi sampai $\eta_{min}$.

**Contoh SFT.** Pada `BOS USER soal ASSISTANT A B END`, saat memprediksi `A` model melihat sampai `ASSISTANT`; saat memprediksi `B`, model juga melihat `A` yang benar (*teacher forcing*). Jika peluang ketiga target `A`, `B`, `END` adalah 0,8; 0,5; 0,25, loss adalah $-\ln(0.8\times0.5\times0.25)/3=0.7675$. Probabilitas token `soal` tidak masuk rata-rata. Jika dua jawaban memiliki 2 dan 8 target aktif dalam satu batch lokal, bobot kontribusinya adalah 2/10 dan 8/10, bukan 1/2 dan 1/2.

## 6. DPO: belajar dari pasangan jawaban

| Urutan | Algoritma | Rumus atau perilaku | Asal |
|---|---|---|---|
| 1 | Buat preferensi offline | Satu prompt $x$, satu jawaban pilihan $y^+$, satu jawaban pembanding $y^-$. Contoh builder membuat pembanding yang hampir benar: atribut fakta tertukar, menjawab alih-alih menerjemahkan, operator matematika salah, atau bug batas pada kode. Filter pasangan identik/prefix serta panjang sesuai resep. | [20] untuk objective; pembuatan pasangan lokal |
| 2 | Muat policy dan referensi | Default launcher: keduanya dimulai dari bobot SFT yang sama. Referensi $\pi_0$ dibekukan; hanya policy $\pi_\theta$ diperbarui. Tidak perlu model reward terpisah atau sampling rollout saat update DPO. | [20] |
| 3 | Encode dua cabang | Gabungkan masing-masing jawaban dengan **prefix yang sama**, BOS dan END. Mask seperti SFT. Jika salah satu cabang terlalu panjang, buang **pasangannya**. Hitung empat skor: policy/ref × chosen/rejected. | [20] + mask lokal |
| 4 | Skor jawaban proyek | $s_\pi(x,y)=\frac1{n_y}\sum_t m_t\log\pi(y_t\mid x,y_{<t})$, $n_y=\sum_t m_t$. **Mean per token**, termasuk target END. DPO asli memakai $\log\pi(y\mid x)$, yaitu **jumlah** log-prob token. | Varian [20] |
| 5 | Margin relatif dan loss yang dicatat | $d=(s_\theta^+-s_0^+)-(s_\theta^--s_0^-)$; $c=\mathrm{clip}(d,-M,M)$; $L_{log}=B^{-1}\sum_b\log(1+e^{-\beta c_b})$. Default $M=4,\ \beta=0.1$. Jika policy = referensi, $d=0$ dan loss awal per pasangan $=\ln 2\approx0.6931$, berapa pun panjang jawabannya. | [20] + clamp lokal |
| 6 | Gradien aktual dua cabang | Definisikan $a=\beta\sigma(-\beta c)\mathbf1[d<M]/B$. Bobot pada gradien **CE per token** adalah $+a/n_+$ untuk chosen dan $-a/n_-$ untuk rejected. Gradien dijumlah, lalu DDP opsional, clip, AdamW dan jadwal langkah seperti SFT. | [20] + gate lokal |
| 7 | Checkpoint policy | `ckpt_dpo_final.safetensors` menjadi model yang dapat dipakai inferensi. Referensi hanya diperlukan saat training DPO. | Lokal |

**Mengapa membedakan loss dan gradien?** Jika $d\ge M$, pasangan dianggap sudah cukup dimenangkan dan gradien nol. Jika $d<-M$, loss yang ditampilkan sudah datar, **tetapi kode tetap mengirim gradien** dengan sigmoid yang dihitung pada $-M$. Jadi backward proyek **bukan** turunan matematis clamp dua sisi. Ini penting bila mencoba mereplikasi hasil dengan autograd biasa.

Kode: [builder hard negative](../scripts/build_dpo_ceiling.py), [`masked_log_probs_batch` dan reduksi mean](../cuda/cuda_ops.cu), [stage 3, `raw_m`, `sig_neg`, `wc`, `wr`](../transformer/train_cuda_unified.cu).

**Contoh DPO (satu pasangan).** Misalkan skor mean chosen/rejected pada policy adalah −0,7/−1,4, dan pada referensi −0,9/−1,1. Policy memperbaiki chosen sebesar 0,2 dan memperburuk rejected sebesar 0,3 relatif ke referensi. Maka $d=0.2-(-0.3)=0.5$, $\beta d=0.05$, loss $=\ln(1+e^{-0.05})\approx0.6685$, di bawah baseline $\ln 2$. Ini perbandingan **relatif**: jika kedua skor policy naik sama besar, margin tidak berubah.

### Angka mana yang benar-benar menjadi default?

| Parameter | Pre-training | SFT | DPO |
|---|---:|---:|---:|
| Batas training dari launcher | 10 miliar token | 2 epoch | 1 epoch bila diaktifkan |
| Batch lokal diminta / panjang | 7 / 512 | 8 / 1.024 | 4 pasangan / 1.024 |
| Peak LR / clip norm | $10^{-4}$ / 0,5 | $2\times10^{-5}$ / 1 | $5\times10^{-6}$ / 1 |
| Warmup | 1% token, maks. 20 juta | 200 langkah | 50 langkah |
| Weight decay matriks | 0,1 | 0,01 | 0,005 |

Sumber angka: [argumen launcher](../scripts/train_pipeline.py) dan pemanggilan AdamW di kedua trainer. Ukuran batch dapat diturunkan oleh pemeriksaan VRAM; flag atau launcher lain dapat mengubah resep. Panjang arsitektur 2.048 tidak berarti setiap sampel training panjangnya 2.048. Anggaran bukan jumlah token yang telah dilatih.

## 7. Inferensi: dari prompt sampai teks keluar

| Urutan | Algoritma native `infer` | Rumus atau perilaku | Asal |
|---|---|---|---|
| 1 | Muat checkpoint, konfigurasi, dan tokenizer yang cocok | Bisa memakai bobot pre-training, SFT, atau DPO. Untuk model chat, format pelatihan penting: dalam `--chat_format` input diakhiri token `ASSISTANT`, **belum** END. Mode raw menerima teks apa adanya. Tambahkan BOS satu kali secara default. | Lokal |
| 2 | Prefill prompt | Kosongkan KV cache tiap pemanggilan generasi. Encode lalu jalankan `forward_one_token` untuk setiap ID prompt pada posisi $0,\dots,P-1$. Logits di posisi $P-1$ memprediksi token jawaban pertama. | [4,21] |
| 3 | Incremental GQA + KV cache | Pada posisi $t$, simpan $K'_t,V_t$ per layer, baca kembali posisi $0..t$; tidak menghitung ulang proyeksi prefix. Cache untuk satu urutan berisi $2LtH_{kv}d_h$ elemen setelah $t$ token. Dibanding menyimpan 20 kepala KV, 5 kepala memerlukan seperempat memori KV. | [7,21] |
| 4 | Penalti repetisi sebelum memilih | Untuk token yang muncul $c\ge1$ kali di jendela **keluaran** terakhir (default 64), $r=1.3+0.2(c-1)$ pada default. Logit positif menjadi $z/r$, lainnya $zr$. Berlaku juga pada greedy. `--hard_block N` opsional melarang pengulangan langsung dan token dengan frekuensi $\ge N$ (ID nonkhusus $\ge16$). | [22] untuk penalti dasar; hitungan/jendela lokal |
| 5a | Greedy, default CLI | Jika temperatur $\tau\le0$, pilih $i^*=\arg\max_i z'_i$ dari logits **setelah penalti**. Tidak perlu menghitung softmax atau menjalankan top-k/top-p. | Aturan argmax |
| 5b | Jika sampling: temperatur dan top-k | Untuk $\tau>0$, $q_i=\mathrm{softmax}(z'/\tau)_i$. Pertahankan $k$ probabilitas terbesar lalu normalisasi ulang (default $k=50$). | [23] untuk top-k |
| 5c | Top-p lalu undian kategorikal | Urutkan $q$ hasil top-k menurun, ambil prefix terkecil dengan massa kumulatif $\ge p$ (default 0,9), **termasuk** token yang melampaui ambang. Normalisasi ulang, ambil $u\sim U(0,1)$ dan pilih token pada interval CDF berisi $u$. Jika massa kosong, fallback ke greedy. | [24] |
| 6 | Berhenti atau keluarkan token | Jika ID terpilih = END, berhenti tanpa mencetak END. Jika lain, decode ID ke byte teks, cetak, perbarui jendela, jalankan satu forward pada posisi berikut. Ulangi sampai END atau `max_tokens` (default 200 token baru). | Lokal |

**Batas konteks:** cache native dialokasikan sesuai `max_seq_len`. Loop `stream_generate` membatasi token baru tetapi tidak mengecek kapasitas cache tiap iterasi: jaga agar **panjang prompt + batas token baru ≤ panjang konteks**. REPL native juga mereset cache per generasi; riwayat hanya berpengaruh jika ada di prompt. Sumber: [alur CLI](../tools/infer.cpp), [alokasi cache dan forward per token](../transformer/transformer.cpp).

**Jalur GGUF/llama.cpp:** [konverter](../scripts/convert_to_gguf.py) memetakan tensor ke layout GGUF, termasuk `w3 → ffn_gate` dan `w1 → ffn_up` agar SiLU tetap pada cabang yang benar. [Runner GGUF](../tools/llama_runner.cpp) menerima **ID yang sudah di-encode tokenizer proyek**, melakukan prefill dalam satu batch, lalu argmax logits mentah per langkah. Berhenti pada EOG (kecuali dinonaktifkan), batas token, atau konteks. Jadi jangan mengharapkan hasil identik dengan default native yang memakai penalti repetisi. GGUF adalah format penyimpanan; kuantisasi bobot adalah pilihan deployment, bukan langkah wajib inferensi atau bagian dari rumus DPO.

**Contoh inferensi (probabilitas ilustratif).** Setelah temperatur, misalkan probabilitas token A/B/C/D adalah 0,50/0,25/0,15/0,10. Dengan top-k=3, D dihapus dan A/B/C dinormalisasi menjadi 0,556/0,278/0,167. Dengan top-p=0,80, A saja belum cukup; A+B sudah 0,833 sehingga B tetap masuk. Setelah normalisasi terakhir distribusinya A=2/3 dan B=1/3. Undian $u=0.70$ memilih B jika urutan CDF adalah A lalu B. Greedy pada logits yang sama memilih A tanpa melakukan undian.

## 8. Paper asli dan sumber primer

Beberapa operasi (packing, mask chat spesifik, gate margin, dan kondisi berhenti) adalah aturan kode, bukan algoritma yang mempunyai paper tersendiri. Untuk teknik yang diadaptasi, kolom kanan membatasi apa yang benar-benar didukung rujukan.

| No. | Sumber primer | Bagian yang dirujuk |
|---:|---|---|
| 1 | Bloom (1970), [Space/Time Trade-offs in Hash Coding with Allowable Errors](https://doi.org/10.1145/362686.362692) | Bloom filter |
| 2 | Gage (1994), [A New Algorithm for Data Compression](https://jacobfilipp.com/DrDobbs/articles/CUJ/1994/9402/gage/gage.htm) | BPE awal; artikel teknis asli |
| 3 | Sennrich, Haddow & Birch (2016), [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/) | Adaptasi BPE menjadi subword NLP |
| 4 | Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Scaled dot-product, multi-head dan masking decoder |
| 5 | Radford et al. (2018), [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) | Pre-training generatif decoder Transformer |
| 6 | Zhang & Sennrich (2019), [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) | RMSNorm |
| 7 | Ainslie et al. (2023), [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) | Pembagian kepala KV; proyek memakai GQA langsung |
| 8 | Su et al. (2021), [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) | RoPE |
| 9 | Milakov & Gimelshein (2018), [Online Normalizer Calculation for Softmax](https://arxiv.org/abs/1805.02867) | Rekurensi max dan penyebut online |
| 10 | He et al. (2015), [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) | Koneksi residual |
| 11 | Shazeer (2020), [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) | SwiGLU |
| 12 | Press & Wolf (2017), [Using the Output Embedding to Improve Language Models](https://aclanthology.org/E17-2025/); Inan et al. (2017), [Tying Word Vectors and Word Classifiers](https://arxiv.org/abs/1611.01462) | Weight tying pada LM (karya independen) |
| 13 | Rumelhart, Hinton & Williams (1986), [Learning Representations by Back-Propagating Errors](https://doi.org/10.1038/323533a0) | Backpropagation |
| 14 | Micikevicius et al. (2017), [Mixed Precision Training](https://arxiv.org/abs/1710.03740) | FP16, bobot master FP32, loss scaling |
| 15 | Pascanu, Mikolov & Bengio (2013), [On the Difficulty of Training Recurrent Neural Networks](https://proceedings.mlr.press/v28/pascanu13.html) | Clipping berdasarkan norm gradien |
| 16 | Loshchilov & Hutter (2016), [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983) | Bentuk cosine annealing; jadwal proyek bukan keseluruhan SGDR |
| 17 | Kingma & Ba (2014), [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) | Momen adaptif dan koreksi bias |
| 18 | Loshchilov & Hutter (2017), [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) | AdamW |
| 19 | Ouyang et al. (2022), [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155) | Tahap SFT demonstrasi; bukan klaim bahwa proyek menjalankan PPO |
| 20 | Rafailov et al. (2023), [Direct Preference Optimization: Your Language Model Is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) | DPO asli, pembanding untuk varian proyek |
| 21 | Shazeer (2019), [Fast Transformer Decoding: One Write-Head Is All You Need](https://arxiv.org/abs/1911.02150) | Analisis decoding inkremental dan bandwidth cache KV, bukan klaim penemuan cache |
| 22 | Keskar et al. (2019), [CTRL: A Conditional Transformer Language Model for Controllable Generation](https://arxiv.org/abs/1909.05858) | Penalized sampling sebagai pembanding |
| 23 | Fan, Lewis & Dauphin (2018), [Hierarchical Neural Story Generation](https://aclanthology.org/P18-1082/) | Top-k sampling dalam generasi teks |
| 24 | Holtzman et al. (2019), [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) | Nucleus atau top-p sampling |
