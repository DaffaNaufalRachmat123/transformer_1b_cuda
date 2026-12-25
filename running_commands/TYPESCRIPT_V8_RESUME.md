# Melanjutkan run v8 dengan add-on TypeScript

Paket `ts_addon_v1.zip` bersifat aditif. Isinya `ts_addon_v1/{corpus/code,sft,dpo,rl,metadata,licenses,tools}`. Yang masuk Stage 1 hanya `corpus/code/*.txt`. Tidak ada checkpoint di paket ini. Jangan memakai repo retail untuk train; tidak ada source internal yang sengaja dikumpulkan.

## Saat pindah sesi Kaggle / VM

1. Tunggu checkpoint **lengkap dari run aktif** di batas save yang sama. Ambil bobot, optimizer, dan `train_state.txt` sebagai satu set; simpan salinan sebelum resume. Jangan campur state 5,01B dengan bobot/optimizer 4,75B. Trainer menemukan file dataset saat startup; menambahkan shard ke proses aktif bukan hot reload.
2. Unggah paket ke storage pribadi yang dipakai run. Ekstrak paket dan arahkan `ADDON` ke direktori yang **langsung berisi** `corpus`, `tools`, dst. Mount v8 asli tetap read-only. Contoh cell bash dijalankan dari root source training:

```bash
set -eu
BASE=/kaggle/input/datasets/naufalrachmat/corpus-pretrain-updated-1/corpus_pretrain_v8
ADDON=/kaggle/working/ts_addon_v1
NEW=/kaggle/working/corpus_v8_plus_ts
CKPT=/kaggle/working/checkpoints
(cd "$ADDON" && sha256sum -c SHA256SUMS)
grep -E '^(tokens_processed|step|tok_fingerprint)=' "$CKPT/train_state.txt"
# Floor 5B agar state lokal 4,75B ditolak. Naikkan ke jumlah token EKSAK
# checkpoint aktif jika diketahui. Floor sendiri tidak membuktikan bobot sepasang.
python3 "$ADDON/tools/overlay.py" --base "$BASE" --addon "$ADDON" --out "$NEW" \
  --checkpoint "$CKPT" --min-tokens 5000000000
python3 scripts/preflight_pretrain.py --data_dir "$NEW" --vocab_dir vocab_9 --bpe bpe_v9.bin
```

3. Gunakan kembali **cell training sukses Anda** dengan `--stages pretrain`, `--resume`, `--data_dir /kaggle/working/corpus_v8_plus_ts`, dan `--checkpoint_dir` menunjuk `CKPT` yang dicek di atas. Pertahankan `--max_tokens 10000000000` sebagai **target TOTAL**, bukan 4,99B. Pertahankan BPE, konfigurasi arsitektur, optimizer, batch, seq, LR, dan `TW_W_*` dari run aktif agar perubahan ini hanya pada data. Referensi flag lengkap: `running_commands/KAGGLE_PRE-TRAINING.md`. Jangan menjalankan ulang cell yang menyalin checkpoint lama di atas checkpoint aktif.
4. Sebelum membiarkan run berjalan, cek log `[RESUME] Optimizer states restored`, `[RESUME] Restored at step=..., tokens=...` dan jumlah file. Dengan snapshot v8 lokal, 54+10 = **64**. Bila muncul `starting fresh`, `cold start`, atau progress tidak cocok, hentikan. Pantau `[prefetch] file=ts_...` selama banyak shard, bukan hanya beberapa step pertama. Simpan evaluasi dengan prompt tetap sebelum dan setelah kelanjutan; bandingkan TS serta Python/EN/JA untuk melihat regresi.

## Porsi TS

Trainer menormalisasi ukuran file **di dalam** bahasa/bucket. Dengan code v8 lokal 4.644.761.910 byte dan add-on 207.613.460 byte, probabilitas pemilihan shard add-on di dalam code ≈4,28%. Pada `TW_W_CODE=0.19` dan total bobot satu, ≈0,81% dari seluruh pemilihan shard. Selama sisa 4,99B token, orde besarnya ≈40,6M token paparan add-on **jika** ukuran shard training dalam token sebanding. Ini bukan kuota pasti; ubah estimasi bila data mount, bobot atau fase berbeda. Menaikkan `TW_W_CODE` menaikkan semua bahasa kode. Symlink ganda ke target sama dideduplikasi, bukan mekanisme pemberat.

## SFT / DPO / RL (setelah pretrain)

Pakai add-on sebagai tambahan set lama, **bukan mengganti seluruh folder train dengan seed kecil**. Contoh berikut membuat tiga view baru berisi file train saja. `SFT`, `DPO`, `RL` di bawah merujuk data lama pada repo training. Evaluasi terpisah menggunakan `*_eval.jsonl`; jangan memasukkannya ke view train.

```bash
set -eu
ADDON=/kaggle/working/ts_addon_v1
V=/kaggle/working/posttrain_plus_ts
test ! -e "$V"
mkdir -p "$V"/{sft,dpo,rl}
ln -s "$(realpath sft_data/sft_mixed_enja/train.jsonl)" "$V/sft/base.jsonl"
ln -s "$(realpath sft_data/dpo_ceiling_enja/train.jsonl)" "$V/dpo/base.jsonl"
ln -s "$(realpath rl_data/ceiling_enja/train.jsonl)" "$V/rl/base.jsonl"
for stage in sft dpo rl; do
  for f in "$ADDON/$stage/"*train.jsonl; do ln -s "$f" "$V/$stage/ts_$(basename "$f")"; done
done
```

Gunakan `--sft_dir "$V/sft"` dan `--dpo_dir "$V/dpo"` di resep stage masing-masing. Untuk Stage 5, default verifier hanya mengerti Python/math. Pada worker **dengan Docker yang berfungsi**, uji dulu:

```bash
docker build -t ts-addon-verifier:v1 "$ADDON/tools"
# Tambahkan ke invocation train_sft_cuda --stage 5 yang biasa:
# --rl_dir "$V/rl" --verifier_cmd "python3 $ADDON/tools/verifier.py"
```

`setup=typescript-contract-v1` menandai TS melewati loader CUDA yang ada. Runner melakukan `tsc --strict` lalu memeriksa output Node terhadap expected vector di host, dengan network disabled, tanpa mount host dan dengan batas resource. Jalur lama tetap memakai `scripts/rl_verifier.py` proyek: jalankan dari root repo training. Jika worker tidak menyediakan Docker (sering terjadi di notebook), paket pretrain/SFT/DPO tetap bisa dipakai; jalankan **RL TS** pada worker yang punya runtime terisolasi. Jangan mengirim RL TS ke verifier Python biasa. Reward ini menilai kontrak input/output fungsi sinkron, bukan UI browser atau agent multi-file.

## Reproduksi di repo source

```bash
python3 -B scripts/typescript_addon/collect.py --out data/ts_addon_rebuild
docker build -t ts-addon-verifier:v1 scripts/typescript_addon
python3 -B scripts/typescript_addon/build_contracts.py data/ts_addon_rebuild
python3 -B scripts/typescript_addon/build_exercises.py data/ts_addon_rebuild data/ts_source_cache
```

Commit upstream dipin di `sources.tsv` dan `build_exercises.py`; path dan hash source yang dipilih tersedia di `metadata`. Dataset pretrain berorientasi source TS/TSX; SFT restorasi baris adalah target dari source asli (bukan klaim compile/test seluruh repo). SFT Exercism dan sebagian DPO/RL sengaja memakai keluarga latihan yang sama untuk training bertahap. Split eval kontrak menggunakan keluarga terpisah di semua stage add-on. Eval kecil ini hanya smoke test, bukan benchmark TypeScript independen. Exact dedup internal tidak menjamin zero near-duplicate terhadap seluruh v8 atau benchmark publik.
# Historical TS-only overlay recipe

For the 11.5B TS/Go/Python extension, use the **merged physical corpus** and `KAGGLE_PRE-TRAINING.md`. Do not build this 10B overlay or apply its old token target.
