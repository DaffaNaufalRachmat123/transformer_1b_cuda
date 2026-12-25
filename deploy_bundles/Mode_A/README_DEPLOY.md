# Paket Siap Deploy Vast.ai — Mode A (Full Single-Pass seq=2048) (`v7.0` Zero-Defect Sealed)

Folder ini **100% mandiri (self-contained)** — seluruh source code C++/CUDA, BPE `vocab_9` (`bpe_v9.bin`), kredensial Google Drive, korpus pre-training v8 (+ `code11` TS/Go/Py + shard CSS/Web `ts_css_web_ecosystem_00.txt`), serta dataset SFT, DPO, dan RL (+ `harness` & 10 `eval_buckets`) sudah berada di dalam folder ini.

## Isi Lengkap Folder Ini (Apa Saja yang Di-upload ke Vast.ai)

| Komponen di Folder Ini | Ukuran | Perintah Upload Otomatis | Tujuan di Server Vast.ai | Kapan Di-upload? |
| :--- | :---: | :--- | :--- | :--- |
| `source_code.zip` *(dibangun dari `./project_src` + `./credentials`)* | `~3,6 MB` | `./deploy.sh source` | `/workspace/transformer_500m_cuda` | **Selalu** (Pretrain, SFT, DPO, RL) |
| `corpus_pretrain_v8/` *(EN, JA, Math, Mixed, Code + CSS/Web, TS, Go, Py)* | `~30 GB` | `./deploy.sh corpus` | `/workspace/corpus_pretrain_v8` | **Hanya saat lanjut Pre-Training** (`9,0B -> 11,5B`) |
| `sft_train_data/` (`511,490` train + `22.639` eval) | `~820 MB` / `~380 MB` | `./deploy.sh postdata` | `/workspace/sft_train_data` | **Saat Post-Training** (SFT -> DPO -> RL) |
| `dpo_train_data/` (`99,378` train + `724` eval) | `~200 MB` / `~90 MB` | `./deploy.sh postdata` | `/workspace/dpo_train_data` | **Saat Post-Training** (otomatis bareng `postdata`) |
| `rl_train_data/` (`28,232` train + `1.057` eval + `harness/` + 10 bucket) | `~165 MB` | `./deploy.sh postdata` | `/workspace/rl_train_data` | **Saat Post-Training** (otomatis bareng `postdata`) |
| Checkpoint terbaru (`~9,0B` dari Kaggle/GDrive) | `~4,5 GB` | Otomatis ditarik dari Google Drive oleh Vast.ai *(atau taruh `checkpoint_latest.zip` di sini lalu `./deploy.sh checkpoint`)* | `/workspace/checkpoints` | Saat mulai di instance Vast.ai baru |

---

## Cara Pakai Cepat (Dari Dalam Folder Ini)

### Skenario 1 — Lanjut Sisa Pre-Training (`9,0B -> 11,5B @ seq=2048`)
1. Edit `.env`: isi `SSH_HOST`, `SSH_PORT`, dan `GPU_MODEL` sesuai instance Vast.ai yang disewa, pastikan `STAGE=pretrain` (di `>=9,0B`, trainer otomatis jalan di `seq=2048`).
2. Jalankan:
   ```bash
   ./deploy.sh all
   ```
   *(Jika Anda tidak menaruh `checkpoint_latest.zip` di folder ini, server Vast.ai otomatis mengunduh checkpoint terbaru langsung dari Google Drive Anda dengan kecepatan penuh server!)*
3. Pantau live log:
   ```bash
   ./deploy.sh monitor
   ```

### Skenario 2 — Menjalankan Post-Training (`SFT -> DPO -> RL` @ `seq=2048`)
1. **Tahap SFT + DPO otomatis berurutan:**
   Ubah `STAGE=sft,dpo` di `.env`, lalu jalankan:
   ```bash
   ./deploy.sh source
   ./deploy.sh postdata
   ./deploy.sh build
   ./deploy.sh start
   ```
   *(Atau cukup `./deploy.sh all` — skrip di folder ini sudah otomatis melewati upload korpus 30 GB jika `STAGE=sft,dpo`!)*
2. **Tahap Stage 5 Verifiable RL (`GRPO + KL` dengan 14 Verifier):**
   Setelah `ckpt_dpo_final.safetensors` selesai, ubah `STAGE=rl` di `.env`, lalu jalankan:
   ```bash
   ./deploy.sh start
   ```
