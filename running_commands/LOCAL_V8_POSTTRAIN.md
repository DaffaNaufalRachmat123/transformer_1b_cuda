# Dataset lokal: v8 + TypeScript dan post-training gabungan

Inventaris fisik terbaru, ukuran per shard dan kelompok sumber code ada di `data/corpus_pretrain_v8/typescript_metadata/current_composition.json`. Persentase byte pada inventaris bukan persentase sampling run. Rujuk `TW_W_*` yang tercatat di log run aktif.

Untuk SFT dengan ekspansi TS/TSX v3, path trainer tetap `sft_train_data`. `ts_expansion.json` di folder tersebut merinci penambahan menurut tugas dan repositori. Contoh baru adalah edit historis dan pemulihan blok AST TS/JSX; bukan bukti build seluruh commit lolos. Sebagian sumber publik juga digunakan di pretrain dan tidak cocok sebagai benchmark independen. Eval lama tidak dipindah ke train. Simpan evaluasi repo independen untuk membandingkan checkpoint.

**Stage 1.** Pakai `--data_dir data/corpus_pretrain_v8`. Sepuluh shard TS berbentuk file biasa di dalam `code/`, bukan symlink. Jangan menjalankan `overlay.py` pada korpus yang sudah digabung. Metadata tambahan ada di `typescript_metadata/merged_inventory.json`; `stats.json` lama adalah laporan build historis. Untuk pindah ke worker yang belum menerima perubahan ini, sinkronkan v8 gabungan **atau** buat overlay dari v8 lama dan paket add-on; jangan melakukan keduanya. Lanjutkan checkpoint lengkap yang paling baru dari run aktif, tokenizer yang sama, `--resume` dan target total 10B.

**Stage 2/3.** Ganti argumen direktori pada command training yang sudah dipakai menjadi `--sft_dir sft_train_data` dan `--dpo_dir dpo_train_data`. Pertahankan batas 1024. Masing-masing direktori mengandung `train.jsonl`, `eval.jsonl`, `manifest.json` dan lisensi sumber TS. Loader otomatis melewatkan filename `eval`. Merge ini meliputi pool asli dan paket v9; **rasio sampling campuran lama tidak dipertahankan**. Periksa evaluasi per domain, bukan hanya rata-rata loss.

**Stage 5.** Gunakan `rl_train_data` dengan verifier yang telah ditambah. Dari root repo training, pada worker yang memiliki Docker:

```bash
docker build -t ts-addon-verifier:v1 -t ts-addon-verifier:v2 scripts/typescript_addon
RL_DIR="$PWD/rl_train_data" \
RL_VERIFIER='python3 scripts/typescript_addon/verifier.py' \
bash scripts/run_rl.sh
```

`typescript-contract-v1` menguji kode yang dihasilkan dengan strict TypeScript dan vektor input/output; `typescript-types-v2` menggunakan tes compiler tanpa menjalankan kode; `typescript-path-v1` mencocokkan nama file dengan file dari commit referensi. Tugas math/Python tetap dikirim ke verifier proyek yang lama. Verifier path mengukur pemilihan di antara kandidat, **bukan** autonomous repo search; verifier input/output tidak mengukur browser UI. Jangan memakai verifier Python saja pada gabungan ini. Folder data dan skrip verifier harus tersedia di worker; perubahan lokal tidak mengubah sesi training yang sedang berjalan.

**Audit.** Setiap `manifest.json` merinci semua input, baris dipertahankan, duplikat dalam payload trainer, tabrakan prompt holdout, baris malformed dan baris melebihi batas token. Evaluasi diberi prioritas atas train lintas pool; bukan pembuktian tidak adanya parafrasa/near-duplicate. `explicit_ts` hanya menghitung metadata bahasa kode yang eksplisit. Repo retail tidak menjadi sumber koleksi tambahan. Untuk training historis, sebuah edit SFT berasal dari diff manusia, bukan sertifikasi seluruh commit lulus build; file lokalisasi diambil dari commit dengan tepat satu file source TS/TSX yang memenuhi filter. Repo `remix-run/history` dicadangkan sebagai eval historis. Pada Type Challenges, keluarga soal dicadangkan konsisten di ketiga stage; kasus runtime disaring dengan oracle dari tes upstream.

**Reproduksi.** `mine_history.py` membaca bare clone di `data/ts_post_cache` (shallow history, sampai 450 commit non-merge yang menyentuh TS per repo); revision sumber tercatat dalam metadata. `mine_unit_cases.py` membaca clone es-toolkit dan verifier Docker. `mine_types.py` memakai clone soal, solusi dan compiler 6.0.3 di `data/ts_post_cache/tooling/node_modules/typescript`. Ketiganya menulis input add-on kedua di `data/ts_post_v2`. `scripts/typescript_addon/merge_posttrain.py` menggabungkannya dengan add-on v1 dan pool asli, menghitung panjang dengan encoder C++ `bpe_v9.bin`, dan menolak menimpa folder release yang sudah ada.
