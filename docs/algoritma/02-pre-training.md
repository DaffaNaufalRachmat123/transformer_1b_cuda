# 02 · Pre-training: dari dokumen ke model dasar

[Indeks](../ALGORITMA_END_TO_END.md) · Sebelumnya: [BPE](01-bpe.md) · Berikutnya: [SFT](03-sft.md)

**Tugas model adalah menebak token aktual berikutnya dari token sebelumnya.** Target berasal dari teks itu sendiri. Setelah training, hasilnya adalah distribusi token, bukan tabel jawaban dan bukan jaminan model sudah bisa mengikuti format percakapan.

## A. Bentuk satu batch

| Urutan | Operasi | Aturan implementasi dan akibatnya |
|---|---|---|
| 1 | Susun korpus | Contoh builder merekonstruksi dokumen menurut sumber, menyimpan newline, memfilter boilerplate dan repetisi per domain, lalu membatasi kuota sumber. Baris separator `<\|endoftext\|>` pada file berformat dokumen menandai batas dokumen untuk pembaca. |
| 2 | Dedup berbasis tanda tangan | Ambil 1.536 karakter awal, NFKC, lowercase, rapikan tanda baca/whitespace, ambil hingga 1.024 karakter. Bloom filter memakai BLAKE2b dan alamat bit $(h_1+i h_2)\bmod M$. Seluruh bit terisi berarti dokumen dianggap duplikat; dua dokumen dapat ditolak karena prefix sama atau positif palsu. Bucket `mixed` sengaja melewati dedup ini. |
| 3 | Pilih file dan posisi | Bobot file $w_f=w_d\,\mathrm{bytes}(f)/\sum_{j\in d}\mathrm{bytes}(j)$, kemudian normalisasi antarseluruh file. Contoh: domain berbobot 0,30 dengan dua file berukuran 1:2 mendapat bobot file 0,10 dan 0,20. Mulai pada offset acak dan selaraskan kembali ke batas dokumen bila formatnya memakai separator. |
| 4 | Tokenisasi dan packing | Setiap dokumen/chunk diapit BOS dan END oleh encoder. Sambung `BOS A END BOS B END`; tidak menambah END kedua. Potong blok panjang $S$, acak blok dalam shard, lalu ambil sampel bergiliran dari shard aktif. Dalam satu blok attention dapat melihat dokumen sebelumnya; tidak ada reset attention pada END. |
| 5 | Shift target | Untuk $t<S-1$, $y_t=x_{t+1}$; $m_t=1$ hanya bila input dan target bukan PAD. Posisi terakhir mask 0. `compute_phases` memakai satu panjang per run. Seed dataset saat mulai/resume adalah $42+1000\lfloor n/10^6\rfloor+\mathrm{rank}$ pada DDP, dengan $n$ token yang sudah diproses. Ini bukan pemulihan kursor data persis per byte. |

## B. Forward: bentuk tensor dan fungsi tiap operasi

Notasi: $B$ batch lokal, $S$ panjang blok, $D=1280$, $F=3584$, $V=49152$. Model memiliki $L=24$ blok; 20 kepala query berbagi 5 kepala KV, masing-masing lebar 64. Dengan $K=320$, jumlah bobot $VD+L(2D^2+2DK+3DF+2D)+D=491.582.720$. Inisialisasi baru memakai seed 42, simpangan baku embedding 0,02, proyeksi $1/\sqrt{\mathrm{fan\_in}}$, gain norm satu. Resume memakai bobot tersimpan.

| Langkah | Keluaran | Perhitungan |
|---|---|---|
| Embedding | $[B,S,D]$ | $h_t=E[x_t]$. ID yang berulang membaca baris embedding yang sama. |
| Pre-norm dan proyeksi | Q: $[B,S,20,64]$; K/V: $[B,S,5,64]$ | $u=\gamma\odot h/\sqrt{\mathrm{mean}(h^2)+10^{-6}}$. Kalikan $u$ dengan $W_q,W_k,W_v$ masing-masing. |
| RoPE | Bentuk Q dan K tetap | Pada setiap pasangan kanal $(a,b)$, putar menjadi $(a\cos\phi-b\sin\phi,a\sin\phi+b\cos\phi)$ dengan $\phi=t/500000^{2j/64}$. V tidak dirotasi. |
| Causal GQA | $[B,S,20,64]$ | Kepala query $h$ membaca KV $g=\lfloor h/4\rfloor$. Untuk posisi $j\le t$, skor $s_j=Q'_{t,h}\cdot K'_{j,g}/8$; hasil $o=\sum_j p_jV_{j,g}$, $p=\mathrm{softmax}(s)$. |
| Softmax online di CUDA | Vektor hasil dan satu log-normalizer per baris | Untuk skor baru $s$, $m'=\max(m,s)$, $c=e^{m-m'}$, $u=e^{s-m'}$, $d'=cd+u$, $a'=ca+uV_j$. Mulai dengan penyebut dan akumulator nol. Hasil $a/d$; simpan $\mathrm{LSE}=m+\ln d$ untuk backward. Satu warp menangani satu baris query. |
| Residual dan FFN | Naik ke $[B,S,F]$, kembali ke $[B,S,D]$ | $r=h+\mathrm{concat}(o)W_o$. Dengan $v=\mathrm{RMSNorm}(r)$, $G=vW_1$, $U=vW_3$, $h'=r+[G\odot(U\sigma(U))]W_2$. SiLU ada pada cabang `w3`. Ulangi blok ini 24 kali. |
| Head terikat dan CE | Logits $[BS,V]$, loss skalar | $H=\mathrm{RMSNorm}(h^{(L)})$, $Z=HE^\top$. Untuk $N=\sum m_t$, $L=-\sum_t m_t\log p_t[y_t]/N$. Batch dijumlahkan dalam indeks $t$. Softmax dihitung stabil dengan mengurangi logit maksimum. |

**Contoh:** pada `[BOS,A,B,END,PAD]`, hanya target `A,B,END` yang aktif. Jika probabilitasnya 0,5; 0,25; 0,8, loss $=-\ln(0.1)/3=0.7675$ nat dan perplexity $=e^L=2.1544$. Dengan default $B=7,S=512$, ada 3.584 baris logits tetapi maksimal **3.577** target aktif. Jangan memakai jumlah baris sebagai penyebut jika mask menonaktifkan sebagian baris.

## C. Backward, stabilisasi, dan pembaruan bobot

| Langkah | Apa yang dihitung | Mengapa diperlukan |
|---|---|---|
| CE dan head | $dZ_{ti}=m_t(p_{ti}-\mathbf1[i=y_t])/N$; $dH=dZ E$; $dE_{out}=dZ^\top H$. | Jika probabilitas token benar terlalu kecil, komponen gradiennya negatif: gradient descent menaikkan logit itu. |
| Blok dalam urutan terbalik | Untuk proyeksi $Y=XW$, $dX=dY W^\top$, $dW=X^\top dY$. Pada residual, gradien juga lewat cabang identitas. Untuk $f=G\odot\mathrm{SiLU}(U)$, $dG=df\odot\mathrm{SiLU}(U)$ dan $dU=df\odot G\odot\mathrm{SiLU}'(U)$. | Kedua proyeksi FFN menerima gradien berbeda meski dimensinya sama. |
| Attention | Rekonstruksi $p_j=e^{s_j-\mathrm{LSE}}$. Dengan $b_j=do\cdot V_j$, $ds_j=p_j(b_j-\sum_i p_i b_i)$. Akumulasikan $dV_j$ dari $p_j\,do$ serta $dQ,dK$ dari dot product berskala. | Beberapa kepala query memakai K/V yang sama; kontribusi ke gradien K/V harus dijumlah, bukan ditimpa. |
| Embedding dan presisi | Tambahkan gradien lookup melalui scatter-add ke $dE_{out}$. Banyak aktivasi/gradien FP16, master weight dan momen FP32. Skala gradien loss saat backward; DDP opsional merata-ratakan gradien antar-rank. Periksa overflow sebelum unscale. | Weight tying berarti satu tensor menerima dua sumber gradien. Loss scaling membantu membawa gradien kecil melalui representasi FP16. |
| Kendali update | Saat overflow, lewati update dan turunkan skala; trainer dapat menggandakannya setelah 2.000 langkah bersih. Clip global: bila $\lVert g\rVert_2>C$, gunakan $gC/(\lVert g\rVert_2+10^{-6})$. `light` memakai antara lain pengecekan loss spike/non-finite; `legacy` dan `adaptive` mempunyai pengendali LR tambahan. | Clipping membatasi ukuran gradien, sedangkan skip tidak menerapkan update yang bersangkutan. |
| AdamW | $m\gets0.9m+0.1g$, $v\gets0.95v+0.05g^2$, koreksi bias $\hat m=m/(1-0.9^k)$ dan $\hat v=v/(1-0.95^k)$. Update $w\gets(1-\eta\lambda)w-\eta\hat m/(\sqrt{\hat v}+10^{-8})$. | Decay matriks 0,1; gain RMSNorm tanpa decay. Hasil FP32 disalin kembali ke bobot kerja FP16. |

**Jadwal dan hasil.** Default [launcher](../../scripts/train_pipeline.py): anggaran $T=10$ miliar token, peak LR $10^{-4}$, clip 0,5, loss scale awal 4.096. Warmup $W=\min(\lfloor T/100\rfloor,20\,000\,000)$: sebelum $W$, LR dasar $=\eta_{max}n/W$. Setelahnya, dengan $q=\mathrm{clip}((n-W)/(T-W),0,1)$, LR dasar $=\eta_{min}+(\eta_{max}-\eta_{min})(1+\cos\pi q)/2$, $\eta_{min}=0.1\eta_{max}$. Angka ini default launcher, bukan bukti training selesai. Bobot `.safetensors` dapat memulai SFT; meneruskan optimisasi juga memakai state langkah/token dan state optimizer yang tersedia.

**Kode:** [builder](../../scripts/build_pretrain_corpus.py), [dataset dan packer](../../transformer/pretrain_dataset.cpp), [konfigurasi](../../config_500m.json), [trainer](../../transformer/train_cuda.cu), [forward/backward](../../transformer/train_step.cuh), [attention](../../cuda/attn_kernels.cuh), [CE](../../cuda/ce_embed_kernels.cuh), [kernel optimizer](../../cuda/cuda_kernels.cu).

**Sumber primer menurut fungsi:** korpus: [Bloom](https://doi.org/10.1145/362686.362692); decoder: [Transformer](https://arxiv.org/abs/1706.03762), [GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf); blok: [RMSNorm](https://arxiv.org/abs/1910.07467), [GQA](https://arxiv.org/abs/2305.13245), [RoPE](https://arxiv.org/abs/2104.09864), [online softmax](https://arxiv.org/abs/1805.02867), [residual](https://arxiv.org/abs/1512.03385), [SwiGLU](https://arxiv.org/abs/2002.05202), [weight tying](https://aclanthology.org/E17-2025/) dan [karya independen Inan et al.](https://arxiv.org/abs/1611.01462); optimisasi: [backpropagation](https://doi.org/10.1038/323533a0), [mixed precision](https://arxiv.org/abs/1710.03740), [gradient clipping](https://proceedings.mlr.press/v28/pascanu13.html), [cosine annealing](https://arxiv.org/abs/1608.03983), [Adam](https://arxiv.org/abs/1412.6980), [AdamW](https://arxiv.org/abs/1711.05101). Jadwal berbasis token dan kebijakan skip adalah implementasi proyek.
