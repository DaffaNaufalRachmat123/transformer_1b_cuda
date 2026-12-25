# 03 · SFT: belajar dari demonstrasi jawaban

[Indeks](../ALGORITMA_END_TO_END.md) · Sebelumnya: [Pre-training](02-pre-training.md) · Berikutnya: [DPO](04-dpo.md)

**Supervised fine-tuning (SFT) mengajarkan apa yang harus ditulis asisten setelah sebuah instruksi.** Model menerima seluruh percakapan sebagai konteks, tetapi hanya prediksi token jawaban yang masuk loss. Tidak ada pencarian jawaban atau sampling saat menghitung loss: token sebelumnya diambil dari demonstrasi (*teacher forcing*).

## A. Dari JSONL sampai batch

Contoh format `text` yang dapat dibaca loader, bukan isi dataset yang diklaim pernah dilatih:

```json
{"text":"<|system|>Jawab singkat.<|user|>Berapakah 2+2?<|assistant|>4<|end|>"}
```

| Urutan | Masukan → keluaran | Perilaku implementasi |
|---|---|---|
| 1 | Checkpoint dasar → model yang dilatih | Launcher memilih bobot pre-training final jika ada, lalu checkpoint pre-training terakhir sebagai fallback; bisa diberi `--sft_base_model`. Ini full fine-tuning, bukan hanya memperbarui head atau adapter. |
| 2 | Direktori → daftar demonstrasi | `load_sft_data` membaca `.jsonl` secara terurut; nama file dengan `eval`, `test`, `holdout` dilewati. Field `text` dibaca dengan penanganan escape seperti newline agar jawaban kode multibaris dapat dipertahankan. |
| 3 | Demonstrasi → ID dan mask | Tambah BOS. Jika teks sudah berakhir dengan END, jangan tambah END kedua. Buang baris lebih panjang dari `max_seq`, tanpa posisi aktif, atau tanpa END. Ini mencegah pemotongan jawaban panjang menghilangkan contoh kapan harus berhenti. |
| 4 | Sampel → permutasi epoch | Seed shuffle $42+\mathrm{epoch}$. Dengan $R$ rank dan batch lokal $B$, batch global berisi $RB$ contoh. Rank $r$ membaca irisan berawal di $i+rB$ dan loop maju $RB$ contoh. Sisa yang tidak cukup membentuk batch global penuh tidak diproses pada epoch itu. |
| 5 | Daftar panjang → tensor berukuran seragam | Untuk panjang terbesar $n$ dalam batch global, $S=\min(S_{cfg},32\lceil\max(64,n+1)/32\rceil)$. Misal $n=67$, maka $S=96$ bila cap mengizinkan. Isi kanan dengan PAD dan mask 0; panjang ini bisa berbeda antarbatch. |

## B. Menempatkan mask dengan benar

Mask $m_t$ adalah bobot untuk **memprediksi target di posisi berikut**, bukan label bahwa *input* di posisi $t$ adalah kata jawaban. Misalkan jawaban terdiri dari dua ID, `A` dan `B`:

| Posisi input | Target berikut | $m_t$ | Apa yang dipelajari? |
|---|---|---:|---|
| BOS | USER | 0 | Awal percakapan hanya konteks. |
| USER | soal | 0 | Model tidak diminta menulis soal pengguna. |
| soal | ASSISTANT | 0 | Marker pembuka disediakan format chat. |
| ASSISTANT | A | 1 | Bagaimana memulai jawaban. |
| A | B | 1 | Bagaimana meneruskan jawaban dengan prefix benar. |
| B | END | 1 | Kapan jawaban selesai. |
| END atau PAD | target pengisi | 0 | Tidak melatih kelanjutan sesudah jawaban. |

`build_assistant_mask` masuk keadaan aktif saat menemukan ASSISTANT dan keluar saat END. Pada chat dengan beberapa segmen asisten yang ditutup END, aturan berlaku untuk tiap segmen. Ini **berbeda dari causal mask**: causal mask menentukan token mana yang boleh *dilihat*; loss mask menentukan prediksi mana yang *dinilai*. Karena `A` bergantung pada representasi soal, bobot yang memproses soal tetap bisa mendapat gradien meski prediksi soal sendiri bernilai nol.

## C. Dari probabilitas menjadi update

| Urutan | Perhitungan | Interpretasi |
|---|---|---|
| 1 | Jalankan embedding → 24 blok RMSNorm/RoPE/GQA/SwiGLU → norm akhir → $Z=HE^\top$. | Forward sama dengan pre-training, termasuk penggunaan embedding sebagai LM head. |
| 2 | $N_A=\sum_{bt}m_{bt}$; $L=-\sum_{bt}m_{bt}\log p_{bt}[y_{bt}]/N_A$. | Satu target aktif mendapat satu suara. Contoh dengan 8 target menyumbang empat kali bobot contoh dengan 2 target pada batch lokal yang sama. |
| 3 | $dZ_{bti}=(m_{bt}/N_A)(p_{bt,i}-\mathbf1[i=y_{bt}])$. Jumlahkan gradien output head dan lookup pada embedding. | Bukan rata-rata loss semua baris PAD. Saat DDP, kode merata-ratakan gradien **yang sudah dinormalisasi per rank**; jika jumlah token aktif per rank berbeda, ini bukan rata-rata global berbobot token. |
| 4 | DDP bila aktif → clip norm → AdamW. | Default launcher meminta 8 contoh/rank, `max_seq=1024`, 2 epoch, peak LR $2\times10^{-5}$, warmup 200 langkah, clip 1. Decay matriks 0,01; gain norm 0. Pemeriksaan VRAM dapat menurunkan batch. |
| 5 | Simpan checkpoint antara dan `ckpt_sft_final.safetensors`. | Checkpoint final dapat langsung dipakai inferensi atau menjadi model awal policy dan referensi DPO. State resume mengidentifikasi langkah, epoch dan posisi sampel. |

**Contoh loss dan gradien.** Jika peluang target `A`, `B`, `END` masing-masing 0,8; 0,5; 0,25, maka $L=-\ln(0.8\times0.5\times0.25)/3=0.7675$ nat. Kontribusi gradien terhadap logit END ketika END adalah target: $(0.25-1)/3=-0.25$. Gradient descent menaikkan logit itu; tanda negatif bukan penalti terhadap END. Untuk posisi `soal` pada tabel, gradien **langsung dari logits posisi tersebut** adalah nol.

**Jadwal per langkah**, dengan indeks $k$ mulai nol, total terjadwal $K$, warmup $W$: selama warmup, $\eta=\eta_{max}\min(1,(k+1)/\max(1,W))$. Sesudah warmup bila $K>W$, $q=\mathrm{clip}((k-W)/(K-W),0,1)$ dan $\eta=\eta_{max}\max(0.1,(1+\cos(\pi q))/2)$. Floor 10% diterapkan setelah cosine, berbeda dengan interpolasi sampai floor pada pre-training. Contoh default: LR update pertama $2\times10^{-5}/200=10^{-7}$.

**Kode:** [launcher](../../scripts/train_pipeline.py), [`load_sft_data`, `build_assistant_mask`, `train_step_ce`, `sched_lr`, stage 2](../../transformer/train_cuda_unified.cu), [forward/backward](../../transformer/train_step.cuh), [kernel CE](../../cuda/ce_embed_kernels.cuh).

**Sumber primer:** Ouyang et al. (2022), [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155), untuk SFT demonstrasi; [AdamW](https://arxiv.org/abs/1711.05101) untuk update; [SGDR](https://arxiv.org/abs/1608.03983) untuk bentuk cosine. Mask target END, pembulatan panjang batch, dan floor LR adalah aturan implementasi di atas.
