# Rencana Verifikasi & Benchmark GPU CUDA Lengkap (`PLAN_01` – `PLAN_06` + Tier 0–2 + 3 Optimasi Pasca-Benchmark)

> [!IMPORTANT]
> **Status Dokumen:** Rencana eksekusi (*belum menyewa GPU apa pun*). Saldo Vast.ai tersisa saat ini **\$0.06** (`Total: 0 instances`). Seluruh skenario dirancang berurutan (**1 instance aktif pada satu waktu**, `trap EXIT` auto-destroy, overlay kode bersih `~355 KB` + `git clone --depth 1` untuk aset statis, **fail-fast**: jika ada kegagalan di GPU murah, instance langsung dihancurkan, diperbaiki & diverifikasi di CPU lokal dulu sebelum menyewa GPU mahal).
> **Catatan Penomoran:** Tidak ada file `PLAN_04_*.md` di repositori; rantai plan aktif adalah `PLAN_01` → `PLAN_02` → `PLAN_03` → `PLAN_05` → `PLAN_06`, ditambah perbaikan audit **Tier 0–2**, perbaikan **`nvcc`**, dan **3 Optimasi Pasca-Benchmark (`Opt #1–#3`)**.

---

## 1. Peta Referensi Benchmark & Pemilihan Minimal GPU

Seluruh pemilihan GPU minimal di bawah ini **berdasarkan bukti empiris benchmark 27 Des 2026 (`ab59e42`) dan 2 Jan 2027 (pasca-`PLAN_05`)** serta harga live Vast.ai (2 Jan 2027, `verified=True`, `reliability>=95%`, `geolocation!=CN`):

| Tier GPU | Arsitektur & Fitur | Bukti Benchmark (`1.374B`, FP8, Muon, `config_1b_128k.json`) | Harga Live Vast.ai | Peran Minimal dalam Plan Ini |
|---|---|---|---:|---|
| **RTX 2080 Ti 11 GB** *(Opsional)* | `sm_75` (Turing, **FP16 only**, `!USE_BF16`) | — (hanya proxy kecil / `grad_check`) | `\$0.0814/hr` | Minimal untuk jalur legacy **`-DUSE_BF16=OFF`** (FP16 + FP32 Muon NS + dynamic loss scaling). |
| **RTX 3090 24 GB** *(Proxy/DDP hemat)* | `sm_86` (Ampere, BF16, **tanpa FP8**) | Tidak muat `1.374B` (spill); muat `config_proxy_120m.json` / `160m` | `\$0.1394/hr` (1×)<br>`\$0.3260/hr` (2×) | Minimal termurah untuk uji fungsional non-FP8 / **DDP 2-GPU proxy** (jika FP8 DDP tidak dibutuhkan). |
| **RTX 4090 24 GB** | `sm_89` (Ada, BF16 + **FP8**) | **GAGAL untuk `1.374B`** (27 Des: *sysmem spill* `0.75K tok/s` — **dilarang untuk 1.37B!**). Muat `proxy_120m`/`160m` & `grad_check`. | `\$0.3485/hr` (1×)<br>`\$0.6194/hr` (2×) | **Minimal untuk 2× GPU DDP + FP8** memakai `config_proxy_120m.json` (`PLAN_01/03/05` DDP). |
| **RTX 5090 32 GB** ⭐ | `sm_120` (Blackwell, BF16 + **FP8**, `nvcc-12.8`) | **Raja `tok/\$` 1.374B `4K–32K`:**<br>• 27 Des (`575W`): `4K B=12` **13.90K** (`112.2M tok/\$`), `16K B=3` **11.37K**, `32K B=1` **10.93K**.<br>• 2 Jan (`500W`, sebelum Opt #1–#3): `4K B=12` **12.20K**, `16K B=3` **9.33K**, `32K B=1` **7.60K** (`opt_ms=383ms`), `4K B=14` **OOM** (batas keras `B=12`). | **`\$0.4009/hr`** (1×)<br>`\$1.0681/hr` (2×) | **Minimal untuk SEMUA tes single-GPU**: build `nvcc`, `grad_check` 26/26, `compute-sanitizer`, `PLAN_01/02/03/05/06`, **validasi `Opt #1` di `32K B=1`** & **`Opt #2` Muon** pada `1.374B` nyata; **2× 5090** minimal untuk `1.374B` DDP penuh. |
| **RTX 4090 48 GB** ⭐ | `sm_89` (Ada, BF16 + **FP8**, `450W`) | **Bukti regresi `a449a9d` paling bersih (`450W` identik):**<br>• 27 Des: `4K B=24` **9.52K**, `32K B=3` **9.24K**, `64K B=1` **8.92K**.<br>• 2 Jan (sebelum Opt #1–#3): `4K B=24` **9.40K** (`H2D fb 20→0`), `32K B=3` **6.30K (-31.8%)**, `64K B=1` **5.60K (-37.2%)** (`bwd_ms=69%`, `opt_ms=440ms`). | **`\$0.4322–\$0.6028/hr`** | **Minimal & ideal untuk verifikasi langsung benchmark A/B:**<br>1. Pemulihan **`Opt #1`** di `32K B=3` & `64K B=1` (`450W` identik).<br>2. **`PLAN_05` H2D oversize (`BS=98K > 256 KiB`)**.<br>3. **`Opt #3` (`--grad_ckpt selective` / `swa` / `every2`)** di arena `~30.5 GB` (`32K B=1` → 6 layer global di-cache). |
| **RTX PRO 6000 Max-Q 96 GB** ⭐ | `sm_120` (Blackwell, BF16 + **FP8**, `nvcc-12.8`) | **Satu-satunya GPU terbukti untuk `1.374B` `128K B=2`:**<br>• 27 Des: `128K B=2` **10.07K** (max `10.6K`, VRAM `89.4/96 GB`, `36.2M tok/\$`), `64K B=3` **11.13K**, `4K B=24` **13.53K**. | **`\$1.1356–\$1.1747/hr`** | **Minimal untuk `128K B=2`** (`BS=262K` = `1 MiB` H2D split + `4,096` tile global `Opt #1`) dan **bukti puncak `Opt #3` (`--grad_ckpt selective`)** di arena `~78 GB` (`12–20` dari `26` layer di-cache!). |

---

## 2. Alur Eksekusi Berurutan & Prinsip Fail-Fast

```mermaid
flowchart TD
    S0["Stage 0: Pre-Flight Lokal (Mac, $0)\nPack overlay 355KB, cek git diff & 0 instances"] --> S1
    S1["Stage 1: 1x RTX 5090 32 GB ($0.40/hr)\nBuild ALL targets, grad_check 26/26, compute-sanitizer,\nPLAN_01/02/03/05/06 E2E + Opt #1/#2 di 1.37B 4K-32K"]
    S1 -->|"ADA FAIL?"| FIX1["Auto-Destroy 5090 -> Perbaiki & Uji CPU Lokal\n-> Re-run hanya item gagal"]
    FIX1 --> S1
    S1 -->|"100% PASS"| S2
    S2["Stage 2: 2x RTX 4090 24 GB ($0.62/hr)\n(atau 2x 3090 $0.33/hr non-FP8)\nSeluruh uji NCCL DDP: PLAN_01, PLAN_03, PLAN_05 Paket D"]
    S2 -->|"ADA FAIL?"| FIX2["Auto-Destroy 2x GPU -> Perbaiki DDP/NCCL\n-> Re-run Stage 2"]
    FIX2 --> S2
    S2 -->|"100% PASS"| S3
    S3["Stage 3: 1x RTX 4090 48 GB ($0.43-$0.60/hr)\nBukti A/B 1.37B: Opt #1 (32K/64K), Opt #2 (Muon),\nOpt #3 (selective/swa/every2) + H2D BS=98K"]
    S3 -->|"100% PASS"| S4
    S4["Stage 4: 1x RTX PRO 6000 96 GB ($1.14-$1.17/hr)\n1.37B 128K B=2 (Opt #1 + H2D 1MiB split)\n& Opt #3 selective pada arena 78 GB"]
    S4 -->|"Opsional Paket 3"| S5["Stage 5: 2x RTX 5090 (1.37B DDP + 3x paired bench)\n& 1x RTX 2080 Ti (sm_75 FP16 !USE_BF16)"]
    S4 -->|"Paket 2 Selesai"| DONE["Verifikasi Total: 0 instances\nLaporan Final + Commit"]
    S5 --> DONE
```

---

## 3. Matriks Lengkap Verifikasi GPU CUDA (`V01` – `V18`)

Setiap poin mencantumkan **Fokus**, **Asal Plan & Changes**, **Keterkaitan Lintas-Plan**, **Minimal GPU**, **Perintah Uji Konkret**, **Expected Outcome**, dan **Protokol Perbaikan Bila FAIL**.

---

### A. Build `nvcc`, Kernel Numerik & Sanitasi Memori (`nvcc` Fixes + `PLAN_05` + `Opt #1/#2/#3`)

#### `V01` — Kompilasi Bersih Seluruh Target CUDA (`USE_DDP=OFF` & `USE_DDP=ON`, `-fno-finite-math-only`)
- **Fokus:** Memastikan seluruh biner CUDA dan CPU-helper terkompilasi tanpa error di `nvcc` + `g++` setelah perbaikan `nvcc`, `P1-H1` (`-fno-finite-math-only`), dan penambahan header baru `grad_ckpt_plan.h`.
- **Asal Plan & Changes:**
  - `nvcc` fixes di [train_cuda.cu](../transformer/train_cuda.cu) (`shell_quote` forward decl, `ModelConfig gate_arch`, `::attn_dispatch_stats()`).
  - `PLAN_01` (`P1-H1`): `-fno-finite-math-only` di [CMakeLists.txt](../CMakeLists.txt).
  - `PLAN_05` + `Opt #1/#2/#3`: [attn_kernels.cuh](../cuda/attn_kernels.cuh), [muon_cuda.cuh](../transformer/muon_cuda.cuh), [train_step.cuh](../transformer/train_step.cuh), [grad_ckpt_plan.h](../transformer/grad_ckpt_plan.h), [train_cuda_unified.cu](../transformer/train_cuda_unified.cu), [grad_check.cu](../cuda/grad_check.cu).
- **Keterkaitan Plan Lain:** Menyentuh seluruh rantai `PLAN_01`, `PLAN_03`, `PLAN_05`, `PLAN_06` (target `infer`).
- **Minimal GPU:** **1× RTX 5090 32 GB** (`sm_120`, `nvcc-12.8`) untuk build `USE_DDP=OFF`; **2× RTX 4090 24 GB** (`sm_89`) untuk verifikasi build `USE_DDP=ON` + NCCL. *(Opsional: **RTX 2080 Ti** untuk `-DUSE_BF16=OFF`)*.
- **Perintah Uji:**
  ```bash
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DUSE_BF16=ON -DUSE_FP8=ON -DUSE_DDP=OFF
  cmake --build build -j$(nproc) --target train_pretrain_cuda train_sft_cuda grad_check test_curriculum test_clkt_packer test_throughput_host infer
  ./build/test_curriculum && ./build/test_clkt_packer && ./build/test_throughput_host
  ```
- **Expected Outcome:** Semua 7 target kompilasi `rc=0` tanpa error; ketiga suite C++ Release (termasuk cek `NaN`/`Inf` pada `test_curriculum` di bawah `-fno-finite-math-only`) **100% PASS**.
- **Jika FAIL → Perbaikan:**
  - Error `nvcc` pada template/overload/include → perbaiki deklarasi/namespace/include di file sumber, ulangi kompilasi lokal/remote.
  - Gagal `test_curriculum` pada `"256:4096@nan"` di Release → verifikasi urutan flag `-ffast-math -fno-finite-math-only` di `CMakeLists.txt` (pastikan `-fno-finite-math-only` muncul *setelah* `-ffast-math` dan diterapkan ke `CMAKE_CXX_FLAGS_RELEASE` / target properties).

---

#### `V02` — `grad_check` Penuh (`TEST 1` – `TEST 26`) + Investigasi 2 Legacy Check `sm_120`
- **Fokus:** Memverifikasi kebenaran matematis seluruh kernel CUDA, khususnya test baru hasil `PLAN_05` (`TEST 24/25/26`) dan test baru hasil 3 optimasi (`TEST 19` selective ckpt `{0,1}` & `{1,0}`, `TEST 21` batched Muon `K=2` + fused quintic NS, `TEST 26` `doc_ids_monotonic=true` vs `false` di `S=2049` Global + SWA2048 & non-monotonik `[2,0,1,-1]`).
- **Asal Plan & Changes:**
  - `PLAN_05` (Paket B, C, E, F) + `Opt #1` (`attn_kernels.cuh`) + `Opt #2` (`muon_cuda.cuh`) + `Opt #3` (`train_step.cuh`).
  - Termasuk 2 temuan legacy di benchmark RTX 5090 2 Jan: `TEST 22` (FP8 2-layer E2E `cos=0.980`, `relerr=0.202`) & `TEST 23` (`min_max_fp16`/`count_nan_inf` di bawah `-use_fast_math`).
- **Keterkaitan Plan Lain:** Menjadi fondasi kebenaran numerik bagi training `PLAN_01` (kurikulum/SWA), `PLAN_03` (CLKT `doc_ids` & `pos_ids`), dan `PLAN_05` (H2D/CE/Attn/RL/DPO).
- **Minimal GPU:** **1× RTX 5090 32 GB** (`sm_120`, Blackwell FP8) — wajib `sm_89+` agar `TEST 22` FP8 benar-benar berjalan (tidak fallback BF16).
- **Perintah Uji:** `./build/grad_check`
- **Expected Outcome:**
  - `TEST 19` (`selective ckpt {0,1}` & `{1,0}` 2D+embed & 1D norms): `cos >= 0.999`, `relerr <= 0.025` (**PASS**).
  - `TEST 21` (`wq`, `wk 64x32 batched K=2`, `w1`, `w2` + Inf-skip): `diag in (0.70, 1.25)`, `off < 0.08`, `desc=1` (**PASS**).
  - `TEST 23(e)` (`WMMA doc_id=-1 tail` + `WMMA NaN propagation`): **PASS**.
  - `TEST 24` (H2D 9/9), `TEST 25` (SFT chunked CE 22/22), `TEST 26` (Attn 32/8 + SWA2048 + `wmma=(9,9)` + `mono vs non-mono Global & SWA2048` `cos >= 0.99999` + `non-mono [2,0,1,-1] vs ref` + RL gather + DPO `ref_cache`): **100% PASS**.
  - Catat status `TEST 22` & `TEST 23(min_max)` pada `sm_120`.
- **Jika FAIL → Perbaikan:**
  - Gagal `TEST 19` selective ckpt → cek apakah `run_layer_body_forward` meninggalkan residual/norm state yang berbeda atau `ArenaScope` me-rewind tensor `cache.layers[l]`.
  - Gagal `TEST 21` Muon batched `K=2` → periksa stride `(long long)mn` / `(long long)mm` pada `cublasGemmStridedBatchedEx` dan `diag_shift = kNS_a / kNS_b` di `muon_prep_B_with_diag_kernel`.
  - Gagal `TEST 26` `mono vs non-mono` → cek batas `kv_loop_start` (`attn_doc_lower_bound`) atau `eff_max_q` (`attn_doc_upper_bound`) pada boundary `S=2049` (tile parsial) dan `SWA=2048`.
  - Gagal legacy `TEST 23` `min_max_fp16` → pisahkan kompilasi utilitas NaN/Inf atau tambahkan `__isnan`/`!isfinite` aman dari `-use_fast_math` (jika disetujui user); gagal legacy `TEST 22` FP8 2-layer di `sm_120` → periksa per-tensor amax scaling `cuda_fp8.cu` pada Blackwell `cuBLASLt`.

---

#### `V03` — `compute-sanitizer` (`memcheck` & `racecheck`) pada Kernel Baru (`Opt #1/#2/#3` + `PLAN_05`)
- **Fokus:** Memastikan **0 memory error** (OOB read/write, uninitialized global/shared memory) dan **0 shared-memory WAR/RAW race condition** pada `gqa_wmma_*` (`doc_ids_monotonic` & warp-shuffle fallback), `muon_prep_B_with_diag_kernel`, H2D ring split, dan selective checkpointing.
- **Asal Plan & Changes:** `PLAN_05` §8 + `Opt #1` (`cuda/attn_kernels.cuh`) + `Opt #2` (`transformer/muon_cuda.cuh`) + `Opt #3` (`transformer/train_step.cuh`).
- **Keterkaitan Plan Lain:** Melindungi seluruh training jangka panjang (`PLAN_01` / `PLAN_03`) dari korupsi memori senyap atau hang nondeterministik.
- **Minimal GPU:** **1× RTX 5090 32 GB** (`sm_120`) — dijalankan satu sesi dengan `V02`. *(Catatan: `compute-sanitizer` lambat 10–20×, jadi jalankan hanya pada binary `grad_check` atau mini-run 2 step `proxy_120m` `seq=256`).*
- **Perintah Uji:**
  ```bash
  compute-sanitizer --tool memcheck --error-exitcode=1 ./build/train_pretrain_cuda \
    --arch_config config_proxy_120m.json --data_dir sample_data_10mb --vocab_dir vocab_10 --bpe bpe_v10.bin \
    --checkpoint_dir /tmp/san_ckpt --seed 42 --optimizer muon --seq 256 --batch_size 2 --grad_accum 1 \
    --grad_ckpt selective --max_tokens 1024 --log_every 1 --save_every 999999 --no_upload_on_phase_end \
    --no_vram_probe_on_switch --reuse_host_buffers --h2d_split_oversize --h2d_slot_kb 1 --h2d_slots 8 --enable_token_cache
  compute-sanitizer --tool racecheck --error-exitcode=1 ./build/train_pretrain_cuda \
    --arch_config config_proxy_120m.json --data_dir sample_data_10mb --vocab_dir vocab_10 --bpe bpe_v10.bin \
    --checkpoint_dir /tmp/san_race --seed 42 --optimizer muon --seq 128 --batch_size 1 --grad_accum 1 \
    --grad_ckpt every2 --max_tokens 256 --log_every 1 --save_every 999999 --no_upload_on_phase_end --no_vram_probe_on_switch
  ```
- **Expected Outcome:** `ERROR SUMMARY: 0 errors` untuk `memcheck` dan `0 hazards` (khususnya `0 WAR/RAW errors`) untuk `racecheck`, exit code `0`.
- **Jika FAIL → Perbaikan:**
  - `racecheck` melaporkan WAR/RAW pada `sKVDoc`/`sQDoc`/`sDocRange` di `attn_kernels.cuh` → tambahkan/geser `__syncthreads()` pada titik akses yang dilaporkan dan re-run `racecheck`.
  - `memcheck` melaporkan OOB pada `muon_prep_B_with_diag_kernel` atau `d_frob_sq` → periksa indeks `idx < total` dan `k < K <= kMaxNsBatch`.

---

### B. `PLAN_01` — Kurikulum, Transisi Fase, Resume Ketat & Atomisitas Checkpoint

#### `V04` — Transisi Multi-Fase GPU (Same-Length + Scaling Length + RoPE Theta + `VRAM-PROBE`)
- **Fokus:** Memverifikasi jadwal kurikulum terpadu (`curriculum.h`), perpindahan fase di GPU (termasuk 2 fase berurutan berpanjang sama & perubahan `rope_theta_global` → re-init tabel RoPE GPU), `ProducerPause` tanpa stall, `batch_for_phase()`, dan `probe_vram_for_context` yang kini memakai estimator [grad_ckpt_plan.h](../transformer/grad_ckpt_plan.h).
- **Asal Plan & Changes:** `PLAN_01` ([curriculum.h](../transformer/curriculum.h), [pretrain_dataset.cpp](../transformer/pretrain_dataset.cpp), [train_cuda.cu](../transformer/train_cuda.cu)) + `Tier 1/2` (`P1-M6`, `P1-L1–L5`) + `Opt #3` (`probe_vram_for_context`).
- **Keterkaitan Plan Lain:** Terkait langsung dengan `PLAN_03` (`transition_phase`, `curriculum_run_meta.json`), `PLAN_05` (`--strict_global_batch` validasi seluruh fase saat startup), dan `Opt #3` (`--grad_ckpt selective`).
- **Minimal GPU:** **1× RTX 5090 32 GB** (memakai `config_proxy_120m.json`, selesai dalam ~20 detik).
- **Perintah Uji:**
  ```bash
  ./build/train_pretrain_cuda --arch_config config_proxy_120m.json --data_dir sample_data_10mb \
    --vocab_dir vocab_10 --bpe bpe_v10.bin --checkpoint_dir /tmp/v04_curr \
    --curriculum "512:4096,512:4096@750000,1024:4096@1000000" --batch_size 4 --global_batch_tokens 2048 \
    --strict_global_batch --optimizer muon --lr_schedule wsd --grad_ckpt selective \
    --log_every 1 --save_every 2 --no_upload_on_phase_end
  ```
- **Expected Outcome:**
  - Startup lolos validasi `--strict_global_batch` untuk ketiga fase (`2048 % (1*4*512)==0`, `2048 % (1*2*1024)==0`).
  - Log mencatat transisi `Phase 1 → Phase 2 (512→512, theta 750000)` lalu `Phase 2 → Phase 3 (512→1024, batch 4→2, theta 1000000)` + `[RoPE] Re-computed global RoPE table` + `[VRAM-PROBE] PASS`.
  - File `curriculum_run_meta.json`, `train_state.txt` (memuat `schedule_digest`, `ref_*`), dan `ckpt_pretrain_final.safetensors` terbentuk; `rc=0`.
- **Jika FAIL → Perbaikan:**
  - `[FATAL][CURRICULUM] Trainer/dataset mismatch` → cek urutan `transition_phase()` dan `g_max_seq`/`g_batch_size` pada fase berpanjang sama.
  - `[VRAM-PROBE] FAIL` palsu pada `selective` → periksa sinkronisasi `estimate_cached_layer_arena_bytes` antara `decide_grad_ckpt_mask` dan `probe_vram_for_context`.

---

#### `V05` — Resume Ketat (`schedule_digest`), Penolakan Checkpoint Lama, Early-Exit Atomik (`P1-H2`) & Legacy Theta (`P1-H3`)
- **Fokus:** Memverifikasi 4 kontrak kritis `PLAN_01` + Tier 0/1:
  1. Resume reguler pada checkpoint valid → lanjut mulus sampai `_final`.
  2. Resume dengan jadwal/hash berbeda atau `train_state.txt` tanpa `schedule_digest` → **ditolak mutlak (`rc != 0`)** sesuai keputusan user.
  3. Early-exit (`--bench_steps 2` atau sinyal `SIGTERM` / `TW_TRAIN_STOP_FILE`) → **tidak** menulis `ckpt_pretrain_final.safetensors` (`P1-H2`/`P3-C2`), sementara `ckpt_pretrain.safetensors` + `train_state.txt` + `sampler_*.state` tetap konsisten.
  4. Resume legacy dengan `rope_theta_global` non-default tetap dipertahankan (`P1-H3`).
- **Asal Plan & Changes:** `PLAN_01` + Tier 0 (`P1-H2`, `P3-C2`) + Tier 1 (`P1-H3`, `P1-M3`).
- **Keterkaitan Plan Lain:** Berdampak langsung pada `PLAN_03` (`stage_already_done()` & exit code) dan `PLAN_05` (`--bench_steps` early stop tidak boleh meninggalkan `_final` palsu).
- **Minimal GPU:** **1× RTX 5090 32 GB** (`config_proxy_120m.json`, ~25 detik).
- **Perintah Uji:**
  1. Jalankan 3 step dengan `--max_tokens 16384 --save_every 2 --bench_jsonl /tmp/v05.jsonl --bench_warmup 1 --bench_steps 2` → pastikan **tidak ada** `ckpt_pretrain_final.safetensors` dan `ckpt_pretrain.safetensors` + `train_state.txt` cocok step=2.
  2. Hapus baris `schedule_digest=` dari salinan `train_state.txt`, jalankan `--resume` → pastikan gagal dengan `[ERR][RESUME]` (`rc=1`).
  3. Pada direktori asli yang utuh, ubah `--curriculum` lalu jalankan `--resume` → pastikan ditolak (`rc=1`).
  4. Jalankan `--resume` dengan jadwal asli → pastikan lanjut dari step=2 sampai `16384` token dan menulis `ckpt_pretrain_final.safetensors` (`rc=0`).
- **Expected Outcome:** Semua 4 sub-kasus tepat sesuai kontrak (sub-kasus 1 tidak membuat `_final`; 2 & 3 `rc=1`; 4 `rc=0` + `_final` valid).
- **Jika FAIL → Perbaikan:** Periksa cabang `save_as_final` di ujung `main()` `train_cuda.cu` (`L4820–L4880`) serta guard `seen_saved_digest` pada blok parse `train_state.txt`.

---

### C. `PLAN_02` — Data Pipeline v10, Packing NFD & Konsumsi GPU End-to-End

#### `V06` — Konsumsi Output `llm_data_pipeline` (v10 + Shard v3 + 6-Bahasa) ke `train_pretrain_cuda` & `infer_gpu.py`
- **Fokus:** Memastikan tidak ada jurang antara pipeline data Python `PLAN_02` (tokenisasi `bpe_v10.bin` SHA-terverifikasi, 6 bahasa termasuk `zh`/`ar` berharakat `P2-M5`/`P2-M6`, packing BOS=0/EOS=4/PAD=15, shard v3 cache-header `P2-H2`, `output_root` tetap `data/corpus_final` sesuai keputusan user) dengan loader C++ GPU dan inferensi GPU.
- **Asal Plan & Changes:** `PLAN_02` ([encoder.py](../llm_data_pipeline/tokenization/encoder.py), [sequence_packer.py](../llm_data_pipeline/tokenization/sequence_packer.py), [shard_writer.py](../llm_data_pipeline/binary_dataset/shard_writer.py), [index_builder.py](../llm_data_pipeline/binary_dataset/index_builder.py), [pipeline_runner.py](../llm_data_pipeline/pipeline_runner.py), [classifier.py](../llm_data_pipeline/language_id/classifier.py), [composition_filter.py](../llm_data_pipeline/filtering/composition_filter.py)).
- **Keterkaitan Plan Lain:** `PLAN_02` adalah pemasok token ID (`BOS=0, EOS=4, PAD=15`) untuk `PLAN_01` (`doc_ids`/`pos_ids`), `PLAN_03` (`BPEReference` v10), dan `PLAN_06` (`get_token_counter()` + verifikasi SHA tokenizer).
- **Minimal GPU:** **1× RTX 5090 32 GB** (hanya ~10 detik tambahan di sesi yang sama; sebagian besar `PLAN_02` sudah lulus CPU, di sini kita verifikasi E2E dengan binary CUDA + GPU PyTorch).
- **Perintah Uji:**
  ```bash
  python3 -O llm_data_pipeline/smoke_test.py --num-docs 60
  python3 -m unittest scripts/test_data_contract.py -q
  # Verifikasi token ID bpe_v10.bin identik antara Python BPEReference dan binary C++ GPU loader
  ```
- **Expected Outcome:** `smoke_test.py` (`-O`) dan `test_data_contract.py` **100% PASS** di lingkungan Linux CUDA; training GPU terhadap `sample_data_10mb` (6 bahasa) + `bpe_v10.bin` menghasilkan loss turun stabil tanpa `NaN/Inf` maupun token OOB (`tok >= 98304`).
- **Jika FAIL → Perbaikan:** Cek perbedaan path/encoding Linux vs macOS (`os.path.realpath`, UTF-8 locale) atau dependensi Python (`fasttext`/`numpy`) di container Docker.

---

### D. `PLAN_03` — CLKT (`--init_from`, Kuota Fakta Defisit Token, `CLKT_SAMPLER_V3`, Gate Eval & Exit Code)

#### `V07` — Fork Stage 3 `--init_from`, Kuota Fakta Berbasis Defisit Token (`P3-H1`/`P3-H2`), Pending-Gate Theta (`P1-H4`) & Exit Code Nonzero (`P3-C2`)
- **Fokus:** Memverifikasi seluruh jalur pembuktian CLKT di GPU secara end-to-end:
  1. Warm-start Stage 3 memakai `--init_from <safetensors>` (menggantikan `--resume` yang rusak oleh `P3-C1`): memuat bobot saja, optimizer/step/sampler bersih.
  2. Penjadwalan `"facts"` berbasis defisit token (`reserved_tokens_`, `P3-H1`) dan rollback saat discard (`P3-H2`/`P3-M4`): pengiriman token fakta mencapai target manifest (tidak lagi macet di 18–37%!).
  3. Checkpoint lintas-batas fase menyimpan `config_phase_<old_ptag>.json` dengan `rope_theta_global` fase lama (`P1-H4`).
  4. Kegagalan kuota atau eval gate mengembalikan **exit code nonzero** (`1..4`, bukan `0` palsu `P3-C2`) dan tidak menulis `_final`.
  5. Paritas `tools/infer --score_stdin` (default vs `--score_reuse_prefix`) & grader `eval_crosslingual_transfer.py` mode `completion` (`P3-H5`).
- **Asal Plan & Changes:** `PLAN_03` + Tier 0 (`P3-C1`, `P3-C2`) + Tier 1 (`P1-H4`, `P3-H1`, `P3-H2`, `P3-H4`, `P3-H5`, `P3-H6`) + Tier 2 (`P3-M1–M9`).
- **Keterkaitan Plan Lain:** Berinteraksi paling erat dengan `PLAN_01` (kurikulum/resume/theta/checkpoint) dan `PLAN_05` (`--enable_token_cache` + `ClktStepGuard` + `--bench_jsonl` pasca-commit).
- **Minimal GPU:** **1× RTX 5090 32 GB** (memakai mini-pilot `config_proxy_120m.json`, `seq=512`, 2 fase pendek + 1 arm `--init_from`, ~2 menit).
- **Perintah Uji:**
  1. Bangun mini-manifest CLKT 2-fase (`fact_budget_pct=15`, `align_budget_pct=20`) dari `build_crosslingual_holdout.py` + `compile_clkt_plan.py` (verifikasi `executable=true`).
  2. Jalankan Stage 2 warm-up `train_pretrain_cuda` (`config_proxy_120m.json`) hingga `ckpt_pretrain_final.safetensors`.
  3. Jalankan Stage 3 arm dengan `--init_from <stage2_final> --clkt_manifest <manifest> --clkt_debug_mask --enable_token_cache --save_every 2`:
     - Verifikasi `CLKT-MASK` 0 fatal error (PairSpan doc_id & pos_id utuh dengan `Opt #1` `doc_ids_monotonic=true`!),
     - Verifikasi `[CLKT][QUOTA]` `facts` & `alignment` **PASS** dalam toleransi,
     - Simulasikan manifest dengan kuota tak terpenuhi / gate gagal → pastikan `rc != 0` dan **tidak ada** `ckpt_pretrain_final.safetensors`.
  4. Jalankan `eval_crosslingual_transfer.py` dengan `./build/infer` pada mode `mc10` (default vs `--score_reuse_prefix`) dan mode `completion`.
- **Expected Outcome:**
  - `--init_from` memulai di `step=0`, bobot terisi dari Stage 2, `CLKT_SAMPLER_V3` commit & restore bersih.
  - Kuota `facts` & `alignment` tercapai (`gap <= tol`, bukan 18–37%).
  - Uji negatif gagal kuota/gate keluar `rc != 0` tanpa `_final`.
  - Skor `mc10` dengan `--score_reuse_prefix` identik dengan default (`max_abs_diff < 1e-4`), dan mode `completion` lolos grader tanpa false `unresolved_prose`.
- **Jika FAIL → Perbaikan:**
  - Defisit `facts` masih kurang dari target → periksa `select_clkt_file_by_deficit()` di `pretrain_dataset.cpp` (pastikan `reserved_tokens_` & `committed` dihitung dalam token non-PAD, bukan jumlah shard).
  - `--init_from` ditolak oleh guard resume → cek cabang `if (!g_init_from.empty())` sebelum `if (g_resume)` di `train_cuda.cu`.
  - `CLKT-MASK` gagal → cek interaksi `doc_ids_cpu` dengan `doc_ids_monotonic` pada boundary PairSpan.

---

### E. `PLAN_05` — Throughput Paket A–F + Post-Training (`train_sft_cuda`) + `infer_gpu.py`

#### `V08` — `train_sft_cuda` (SFT `--sft_ce_chunk`, DPO `--dpo_ref_cache`, RL `--rl_gather_hidden`) di GPU
- **Fokus:** Memverifikasi seluruh jalur post-training `PLAN_05` Paket C & F secara live di GPU (pada benchmark 2 Jan kemarin `train_sft_cuda` belum sempat di-compile & diuji live!):
  1. SFT: `--sft_ce_chunk 0` vs `--sft_ce_chunk 512` (loss & grad identik, VRAM puncak turun signifikan, guard batch kosong tidak memajukan optimizer).
  2. DPO: `--dpo_ref_cache` (2 epoch di atas dataset mikro → epoch 1 `misses=N, hits=0`, epoch 2 `hits=N`, loss identik dengan cache OFF, bounded cap=128).
  3. RL: `--rl_gather_hidden` vs baseline (rollout & KL/loss identik dengan seed sama, penurunan peak VRAM proyeksi LM-head).
- **Asal Plan & Changes:** `PLAN_05` Paket C & F ([train_cuda_unified.cu](../transformer/train_cuda_unified.cu)) + `P5-M8` (`cuda::sync()` teardown) + `P5-L4` (`#include <utility>`).
- **Keterkaitan Plan Lain:** Mendukung pelatihan SFT/DPO/RL untuk model agent `PLAN_06` (`compacted_steps.py`).
- **Minimal GPU:** **1× RTX 5090 32 GB** (`config_proxy_120m.json`, ~1.5 menit; bisa juga jalan di RTX 4090 24 GB).
- **Perintah Uji:**
  - SFT A/B: `./build/train_sft_cuda --stage sft --arch_config config_proxy_120m.json ... --sft_ce_chunk 0` vs `--sft_ce_chunk 512` (3 step, seed sama).
  - DPO A/B: `./build/train_sft_cuda --stage dpo ... --epochs 2` vs `--dpo_ref_cache` (cek log `[DPO][REF-CACHE] hits=... misses=...`).
  - RL A/B: `./build/train_sft_cuda --stage rl ... --n_samples 4 --rl_max_new 16` vs `--rl_gather_hidden`.
- **Expected Outcome:** Semua 3 stage `rc=0`, 0 CUDA error, loss SFT/DPO selisih `< 1e-3`, `[DPO][REF-CACHE]` mencatat `hits > 0` pada epoch 2, VRAM puncak SFT `--sft_ce_chunk 512` & RL `--rl_gather_hidden` lebih rendah dari baseline.
- **Jika FAIL → Perbaikan:**
  - Compile/runtime error pada `slice_rows_2d` / `forward_hidden` → periksa `hidden.ndim = 2` dan `ArenaScope` di `train_cuda_unified.cu`.
  - DPO cache miss terus di epoch 2 → cek urutan shuffle/batching dan struktur `ref_key`.

---

#### `V09` — `infer_gpu.py` Chunked Prefill (`--prefill_block`) + Opt-In `--clone_swa_kv` + Paritas `<|think|>` (`P6-M9`)
- **Fokus:** Memverifikasi Paket E `PLAN_05` (`--prefill_block 512/1024`), perbaikan `P5-M6` (`--clone_swa_kv` opt-in), dan perbaikan lintas-plan `P6-M9` (`infer_gpu.py` tidak lagi membuang penanda `<|think|>` / `<|/think|>` saat decode, sehingga kompatibel dengan `PLAN_06` `parse_tool_call()`!).
- **Asal Plan & Changes:** `PLAN_05` Paket E + `Tier 2` (`P5-M6`, `P6-M9`) di [infer_gpu.py](../scripts/infer_gpu.py).
- **Keterkaitan Plan Lain:** Kritis untuk `PLAN_06` (menjalankan `run_agent_cli.py` dengan inferensi GPU cepat alih-alih CPU `infer.cpp`).
- **Minimal GPU:** **1× RTX 5090 32 GB** (atau GPU CUDA apa pun dengan PyTorch CUDA — ~30 detik).
- **Perintah Uji:**
  ```bash
  python3 scripts/infer_gpu.py --model <proxy_ckpt> --config config_proxy_120m.json --vocab vocab_10 \
    --prompt "<|think|>plan<|/think|>{\"tool\":\"read\"}" --max_tokens 16 --temperature 0 --prefill_block 0
  # Ulangi dengan --prefill_block 64 --clone_swa_kv dan bandingkan token/teks output (termasuk special token <|think|>)
  ```
- **Expected Outcome:** Output greedy (`--temperature 0`) antara `--prefill_block 0`, `--prefill_block 64`, dan `--prefill_block 64 --clone_swa_kv` **identik 100%** (termasuk pada prompt > `swa_window=2048`!), dan `<|think|>` / `<|/think|>` tetap dipertahankan saat decode.
- **Jika FAIL → Perbaikan:** Periksa offset posisi RoPE & slicing ring buffer SWA di `infer_gpu.py` saat `prefill_block < prompt_len`, serta argumen `skip_special` di tokenizer decode `infer_gpu.py:573`.

---

#### `V10` — Replay Signature Deterministik & `bench_committed.py` (`PLAN_05` Paket A/B)
- **Fokus:** Memverifikasi bahwa mengaktifkan seluruh flag `PLAN_05` + `Opt #1/#2/#3` menghasilkan **data-stream replay signature (`--bench_replay_sig`) bit-identik** terhadap baseline, serta memeriksa akurasi `h2d_slot_waits` (`P5-H5` via `cudaEventQuery`), `PCI Bus ID` untuk `power_cap_w` (`P5-M3`), dan validasi `bench_committed.py` (`P5-H3`, `P5-M5`).
- **Asal Plan & Changes:** `PLAN_05` Paket A/B + Tier 1/2 (`P5-H3`, `P5-H4`, `P5-H5`, `P5-M3`, `P5-M4`, `P5-M5`) di [train_cuda.cu](../transformer/train_cuda.cu), [cuda_context.cu](../cuda/cuda_context.cu), dan [bench_committed.py](../scripts/bench_committed.py).
- **Keterkaitan Plan Lain:** Menjamin seluruh optimasi throughput tidak pernah menggeser urutan data/seed/mask `PLAN_01` & `PLAN_03`.
- **Minimal GPU:** **1× RTX 5090 32 GB** (otomatis terverifikasi bersamaan dengan run A/B `V13`!).
- **Perintah Uji:** Jalankan pasangan Baseline vs Candidate dengan `--bench_jsonl` + `--bench_replay_sig` (seed sama, `warmup=1`, `steps=3`) lalu evaluasi dengan:
  ```bash
  python3 scripts/bench_committed.py --baseline /tmp/base.jsonl --candidate /tmp/cand.jsonl \
    --baseline_sig /tmp/base.sig.jsonl --candidate_sig /tmp/cand.sig.jsonl --min_repeats 1
  ```
- **Expected Outcome:** Hash `ids`, `tgt`, `msk`, `doc`, `pos` pada setiap step **100% cocok** (`replay_sig_match=True`), `power_cap_w` terisi benar walau `CUDA_VISIBLE_DEVICES` diset, `h2d_slot_waits` hanya naik bila ring benar-benar *busy* (`cudaErrorNotReady`), dan `bench_committed.py` keluar `rc=0`.
- **Jika FAIL → Perbaikan:** Jika `replay_sig` berbeda, bandingkan field mana (`doc`/`pos`/`ids`) yang melenceng—biasanya terkait `enable_token_cache` atau `hoisted_*` buffer yang lupa di-reset (`mask_cpu` zero-fill!).

---

### F. Multi-GPU NCCL DDP (`PLAN_01` + `PLAN_03` + `PLAN_05` Paket D)

#### `V11` — DDP 2-GPU: `--ddp_event_handoff` (`P5-H1`/`P5-H2`), Teardown Sync (`P5-M8`), Consensus `crossed_boundary` (`P1-H5`) & Canonical CLKT Quotas (`P3-H3`)
- **Fokus:** Menguji **seluruh jalur multi-GPU NCCL** yang belum pernah tersentuh pada benchmark single-GPU 2 Jan:
  1. Build `-DUSE_DDP=ON` untuk `train_pretrain_cuda` dan `train_sft_cuda`.
  2. `PLAN_05` Paket D: `--ddp --ddp_event_handoff` (dengan `--debug_steps 2` untuk memverifikasi `P5-H1`: `ts::g_debug_fwd_count == 0` benar-benar mengaktifkan `reduce_then_wait` setelah 2 step debug!) — paritas loss & gradien vs `--ddp` tanpa `--ddp_event_handoff`.
  3. `PLAN_01` (`P1-H5`) & `PLAN_03` (`P3-H3`): resume DDP lintas-batas fase CLKT & `check_clkt_quotas_phase()` iterasi kunci kanonik dari manifest — **0 NCCL deadlock**!
  4. `train_sft_cuda --stage sft --ddp --ddp_event_handoff`: rank non-main melakukan `cuda::sync()` sebelum teardown (`P5-M8`) tanpa crash/abort.
  5. `bench_committed.py` agregasi multi-rank (`rank0` + `rank1`, menolak file rank duplikat `P5-H3`).
- **Asal Plan & Changes:** `PLAN_01` (`P1-H5`), `PLAN_03` (`P3-H3`), `PLAN_05` Paket D (`P5-H1`, `P5-H2`, `P5-M2`, `P5-M8`) di [cuda_ddp.h](../cuda/cuda_ddp.h), [train_cuda.cu](../transformer/train_cuda.cu), [train_cuda_unified.cu](../transformer/train_cuda_unified.cu).
- **Keterkaitan Plan Lain:** Titik temu paling rawan deadlock antara `PLAN_01`, `PLAN_03`, dan `PLAN_05` pada cluster multi-GPU.
- **Minimal GPU:**
  - **Minimal hemat (FP8 + NCCL DDP proxy `120M`):** **2× RTX 4090 24 GB** (`\$0.6194/hr`, `sm_89`, ~15–18 menit = **`~\$0.18`**) — atau **2× RTX 3090 24 GB** (`\$0.3260/hr`, ~18 menit = **`~\$0.10`**) bila hanya menguji BF16 DDP tanpa FP8.
  - **Minimal untuk `1.374B` DDP penuh (Paket 3):** **2× RTX 5090 32 GB** (`\$1.0681/hr`, `sm_120`, karena `1.374B` OOM/spill di 24 GB!).
- **Perintah Uji:**
  ```bash
  # 1. Pretrain DDP baseline vs --ddp_event_handoff (dengan --debug_steps 2 & --bench_jsonl)
  ./build/train_pretrain_cuda --arch_config config_proxy_120m.json --data_dir sample_data_10mb \
    --vocab_dir vocab_10 --bpe bpe_v10.bin --checkpoint_dir /tmp/ddp_ev --ddp --num_gpus 2 \
    --ddp_event_handoff --debug_steps 2 --optimizer muon --seq 1024 --batch_size 2 --global_batch_tokens 8192 \
    --strict_global_batch --fp8 --bench_jsonl /tmp/ddp_ev_{rank}.jsonl --bench_warmup 2 --bench_steps 4 \
    --max_tokens 81920 --log_every 1 --save_every 999999 --no_upload_on_phase_end --no_vram_probe_on_switch
  # 2. CLKT DDP 2-fase resume lintas-batas + quota check (0 deadlock)
  # 3. SFT DDP --ddp_event_handoff teardown test pada train_sft_cuda
  ```
- **Expected Outcome:**
  - Rank 0 & Rank 1 selesai serentak `rc=0` (0 NCCL hang/timeout dalam `< 60s`), `metadata.ddp_event_handoff=true`.
  - Loss step-by-step `--ddp_event_handoff` vs baseline identik (`diff < 1e-3`).
  - `train_sft_cuda` exit `0` bersih pada kedua rank (0 `cudaError` saat `destroy()`).
  - `bench_committed.py` mengagregasi `ddp_ev_0.jsonl` + `ddp_ev_1.jsonl` sukses.
- **Jika FAIL → Perbaikan:**
  - Hang pada kolektif NCCL → jalankan dengan `NCCL_DEBUG=INFO` dan cek urutan `allreduce_u64_sum` vs `reduce_then_wait` di `train_cuda.cu:4165–4205`.
  - Crash/race saat teardown SFT → cek apakah `cuda::ddp::shutdown()` dipanggil sesudah `cuda::sync()` di semua rank.

---

### G. `PLAN_06` — Agent Compaction, Crash Recovery & Integrasi Checkpoint GPU

#### `V12` — Verifikasi `run_agent_cli.py` + `SessionStore` (`P6-C1`) + Validasi Checkpoint Hasil GPU (`P6-H2`)
- **Fokus:** Memverifikasi `PLAN_06` memakai checkpoint SafeTensors **nyata** yang baru ditulis oleh `train_pretrain_cuda` di GPU:
  1. `verify_checkpoint_and_assets()` (`P6-H2`) memverifikasi `embed.weight` & `final_rms.weight`, sidecar `run_*.json`, dan hash tokenizer v10.
  2. `SessionStore` crash-recovery ganda (`edit_aborted`, `P6-C1`), otorisasi baca dengan baris kosong akhir (`P6-H1`), deteksi loop kebal `obs_id` (`P6-H6`), keamanan path null-byte & symlink (`P6-M1`/`P6-M2`), serta integrasi dengan `./build/infer` dan `scripts/infer_gpu.py` (`P6-M9`).
- **Asal Plan & Changes:** `PLAN_06` + Tier 0 (`P6-C1`) + Tier 1 (`P6-H1–H6`) + Tier 2 (`P6-M1–M10`).
- **Keterkaitan Plan Lain:** Konsumen akhir checkpoint `PLAN_01`/`PLAN_03` (`train_pipeline.py` sidecar `run_*.json`), tokenizer `PLAN_02` (`vocab_10`), dan backend inferensi `PLAN_05` (`infer_gpu.py`).
- **Minimal GPU:** **1× RTX 5090 32 GB** (hanya ~20 detik di akhir Stage 1, memanfaatkan checkpoint `proxy_120m` dari `V04`).
- **Perintah Uji:**
  ```bash
  python3 -m unittest discover -s scripts/agent_compaction -p "test*.py" -q
  python3 scripts/agent_compaction/run_agent_cli.py --check_only \
    --model /tmp/v04_curr/ckpt_pretrain_final.safetensors \
    --config config_proxy_120m.json --vocab vocab_10 --infer_bin ./build/infer
  ```
- **Expected Outcome:** `16/16` tes agent PASS di Linux; validasi checkpoint GPU nyata lulus (`embed.weight`, `final_rms.weight`, dimensi `vocab_size=98304`, dan hash v10 cocok); pengujian negatif config tanpa `max_seq_len` keluar dengan exit code `2` (`P6-H5`).
- **Jika FAIL → Perbaikan:** Cek apakah `train_cuda.cu` menulis metadata/sidecar sesuai parser `run_agent_cli.py:107–199` (periksa `vocab_sha256` / `merges_sha256` saat tidak melalui `train_pipeline.py`).

---

### H. Benchmark A/B `1.374B` — Bukti Performa 3 Optimasi Pasca-Benchmark (`Opt #1`, `Opt #2`, `Opt #3`)

Seluruh tes `V13`–`V16` memakai **model penuh `1.374B` ([config_1b_128k.json](../config_1b_128k.json))**, FP8, Muon + WSD, `sample_data_10mb`, `bpe_v10.bin`, `--bench_jsonl` + `--bench_events` (`1 warmup + 3 measured` untuk verifikasi cepat; atau `3×` repeat untuk promosi formal `PLAN_05` §8), dan **memilih GPU yang persis sama dengan benchmark 27 Des & 2 Jan** agar perbandingan 100% *apples-to-apples*!

#### `V13` — Benchmark `1.374B` di **RTX 5090 32 GB (`sm_120`)**: Bukti `Opt #1` (`32K B=1`) + `Opt #2` (Muon) + Amortisasi `global_batch_tokens`
- **Fokus:** Membandingkan angka baru terhadap baseline 2 Jan (`RTX 5090 32 GB`) & 27 Des:
  - `4K B=12` (`grad_accum=1` vs `--global_batch_tokens 262144` → `grad_accum=5`)
  - `16K B=3`
  - `32K B=1` (`--bench_events` untuk melihat penurunan langsung `fwd_ms`, `bwd_ms`, dan `opt_ms`!)
  - Cek fallback aman `--grad_ckpt selective` pada `4K B=12` (harus otomatis memilih `26/26 ckpt` dan **tidak OOM**!).
- **Asal Plan & Changes:** `Opt #1` (`doc_ids_monotonic`), `Opt #2` (Muon fused+batched + amortisasi `global_batch_tokens`), `Opt #3` (graceful fallback `selective` di VRAM ketat), `PLAN_05` (Paket A/B/E).
- **Keterkaitan Plan Lain:** Memvalidasi langsung konfigurasi produksi `4K–32K` di `scripts/run_1b_opt.sh` (`PLAN_01`) dan `PLAN_05`.
- **Minimal GPU:** **1× RTX 5090 32 GB** (`\$0.4009/hr`, dipilih sesuai benchmark 27 Des & 2 Jan — `4090 24 GB` OOM/spill!).
- **Expected Outcome (Target Kuantitatif vs Baseline 2 Jan pada RTX 5090):**
  - `32K B=1`: naik dari **`7.60K` → `≥9.8K–10.8K tok/s`** (`+29% s.d. +42%`! Pada host `575W` kembali menyamai/melampaui `10.93K` 27 Des).
  - `16K B=3`: naik dari **`9.33K` → `≥10.5K–11.5K tok/s`** (`+13% s.d. +23%`).
  - `opt_ms` (Muon NS, dari `--bench_events`): turun dari **`383 ms` → `~250–310 ms`** (`-20% s.d. -35%` berkat 0 D2D copy `cur_X→next_X` + strided-batched `wk/wv`).
  - `4K B=12` dengan `--global_batch_tokens 262144` (`ga=5`): gain tambahan **`+6–8%`** dibanding `ga=1` (total `~13.0K–14.8K tok/s`).
  - `--grad_ckpt selective` di `4K B=12`: log `[VRAM-PROBE]`/`[PHASE]` menampilkan `grad_ckpt=on` (`26/26`), VRAM `~30.7 GB`, **0 OOM**.
  - Loss step 1–4 cocok dengan baseline (`11.89 → 10.65`, selisih `< 0.01`).
- **Jika FAIL → Perbaikan:**
  - `32K B=1` belum naik → cek apakah `dims.doc_ids_monotonic` benar `true` (tambahkan counter/log sementara), dan profil `fwd_ms`/`bwd_ms` vs `2 Jan` (`937 ms` / `2819 ms`).
  - `opt_ms` tidak turun → periksa apakah `K=11` `cublasGemmStridedBatchedEx` memicu fallback algoritma cuBLAS lambat di `sm_120`; coba `CUBLAS_GEMM_DEFAULT_TENSOR_OP` vs loop `K=4/8`.
  - OOM pada `--grad_ckpt selective` → turunkan plafon budget di `grad_ckpt_plan.h` dari `80%` → `72%` arena.

---

#### `V14` — Benchmark `1.374B` di **RTX 4090 48 GB (`sm_89`, `450W`)**: Bukti Bersih `Opt #1` (`32K`/`64K`) + `Opt #2` (`4K B=24`) + `Opt #3` (`selective`/`swa`/`every2`)
- **Fokus:** Hardware `450W` yang **100% identik** dengan benchmark 27 Des & 2 Jan—memberikan bukti kausal paling bersih:
  1. `4K B=24` (`BS=98K`, `H2D 393 KiB > 256 KiB`): `PLAN_05` `sync_fallback 20→0` + penurunan `opt_ms` Muon (`440ms → ~300ms`).
  2. `32K B=3` (`BS=98K`): membuktikan pemulihan penuh dari **`6.30K` → `≥9.24K+ tok/s`** (**`+46%`+!**).
  3. `64K B=1` (`BS=65K` + `--bench_events`): membuktikan pemulihan penuh dari **`5.60K` → `≥8.92K+ tok/s`** (**`+59%`+!**, `bwd_ms` turun drastis dari `8084 ms` → `~5100 ms`).
  4. **`Opt #3` Selective Checkpointing** di `32K B=1` (`BS=32K`, arena `~30.5 GB`) dan `4K B=12`: membandingkan `--grad_ckpt on` (`26/26`) vs `--grad_ckpt selective` (~`20/26`, 6 layer global di-cache!) vs `--grad_ckpt swa` (`19/26`, 7/7 global di-cache!) — mengukur pengurangan `bwd_ms` & peningkatan `tok/s` tanpa OOM!
- **Asal Plan & Changes:** `Opt #1`, `Opt #2`, `Opt #3`, `PLAN_05` Paket B (`h2d_slot_kb=512`, `h2d_slots=16`).
- **Keterkaitan Plan Lain:** Memvalidasi sweet-spot training produksi `32K–64K` pada GPU kelas 48 GB (`PLAN_01` + `PLAN_05`).
- **Minimal GPU:** **1× RTX 4090 48 GB** (`\$0.4322–\$0.6028/hr`, persis GPU benchmark 27 Des & 2 Jan).
- **Expected Outcome:**
  - `32K B=3`: **`≥9.2K tok/s`** (naik **`+46%+`** dari `6.30K` 2 Jan; menyamai/melampaui `9.24K` 27 Des), `H2D sync_fallback = 0`.
  - `64K B=1`: **`≥8.9K tok/s`** (naik **`+59%+`** dari `5.60K` 2 Jan; menyamai/melampaui `8.92K` 27 Des), `ATTN-STATS ref=0 fb=0`.
  - `32K B=1` `--grad_ckpt selective` vs `on`: `grad_ckpt=selective(20/26)` (atau `19–21/26`), VRAM `< 47 GB` (0 OOM), `bwd_ms` turun **`~12–20%`**, `tok/s` naik **`+8–15%`**, loss step 1–4 identik (`diff < 0.005`)!
- **Jika FAIL → Perbaikan:**
  - OOM pada `selective` di `32K B=1` / `swa` → cek `peak_alloc_bytes` aktual vs `estimate_cached_layer_arena_bytes()`, naikkan margin keamanan dari `+10%` → `+15%` atau budget `80% → 75%` di `transformer/grad_ckpt_plan.h`.
  - `64K B=1` masih `< 8.5K` → periksa apakah `bwd_dkv` masih terkena stall load pada `sQDoc` atau register spill akibat `attn_doc_upper_bound` (`--ptxas-options=-v` untuk cek register count!).

---

#### `V15` — Benchmark `1.374B` di **RTX PRO 6000 Max-Q 96 GB (`sm_120`)**: `128K B=2` + Puncak `Opt #3` (`selective` Arena `78 GB`)
- **Fokus:** Dua skenario ekstrem yang **hanya muat di GPU ≥ 96 GB**:
  1. **`128K B=2`** (`BS=262,144`, `1 MiB` H2D transfer — memicu **`h2d_split_chunks > 0`** pada `slot_kb=512`!, `4,096` tile global attention): membandingkan Baseline (`CE=2048`) vs `PLAN_05 + CE=4096 + Opt #1 + Opt #2` (`--bench_events`).
  2. **Puncak `Opt #3` (`--grad_ckpt selective`)** di arena `~78 GB`:
     - `4K B=12` (`BS=49K`): `selective` men-cache **`~12/26` layer** (7/7 global + 5 SWA) vs `--grad_ckpt on` (`26/26`).
     - `16K B=2` (`BS=32K`): `selective` men-cache **`~20/26` layer** vs `--grad_ckpt on` (`26/26`).
- **Asal Plan & Changes:** `Opt #1` (`4,096` tile global `128K`), `Opt #2` (Muon), `Opt #3` (`selective` di arena besar), `PLAN_05` Paket B (`h2d_split_oversize` untuk transfer `1 MiB > 512 KiB`!).
- **Keterkaitan Plan Lain:** Fase puncak `p5/p6` kurikulum `260b_128k` (`PLAN_01`) & validasi H2D split `1 MiB` (`PLAN_05`).
- **Minimal GPU:** **1× RTX PRO 6000 Max-Q 96 GB** (`\$1.1356–\$1.1747/hr`, persis GPU benchmark `128K B=2` 27 Des).
- **Expected Outcome:**
  - `128K B=2`: **`≥10.2K–11.5K tok/s`** (menyamai/melampaui `10.07K` 27 Des), VRAM `< 92 GB`, `H2D-STATS` mencatat **`oversize=0, sync_fallback=0, split_chunks > 0`** (bukti live fitur split H2D bekerja pada transfer `1 MiB`!), `ATTN-STATS ref=0 fb=0`.
  - `4K B=12` & `16K B=2` (`selective` vs `on`): `bwd_ms` turun **`~25–40%`**, throughput `tok/s` naik **`+15–28%`**, `0 OOM`, loss identik (`diff < 0.005`)!
- **Jika FAIL → Perbaikan:**
  - `128K B=2` OOM dengan `CE=4096` → turunkan `CE` ke `2048` (menghemat `768 MiB` logits/d_logits).
  - `h2d_split_chunks == 0` saat `128K B=2` (`slot_kb=512`) → cek ukuran transfer `BS * sizeof(int) = 262144 * 4 = 1 MiB > 512 KiB` di `cuda_context.cu:copy_h2d_async`.

---

### I. Skenario Opsional Paket 3 (Full Production Sign-Off)

#### `V16` — `1.374B` Full DDP 2-GPU & Promosi Formal `PLAN_05` §8 (`3×` Paired Repeat)
- **Fokus:** Menguji `1.374B` penuh pada **2× RTX 5090 32 GB** (`\$1.0681/hr`) dengan `--ddp --ddp_event_handoff --global_batch_tokens 262144`, plus 3× repeat paired benchmark lewat `bench_committed.py` (`min_repeats=3`, syarat promosi `>= 5% + noise`).
- **Minimal GPU:** **2× RTX 5090 32 GB** (`\$1.0681/hr`, Japan 6.1 Gbps — satu-satunya 2-GPU termurah yang muat `1.374B` tanpa spill).
- **Expected Outcome:** Scaling efisiensi 2-GPU `≥ 1.75×`, `--ddp_event_handoff` menunjukkan `comm_ms`/wall-clock lebih baik atau setara tanpa regresi, `bench_committed.py` lulus validasi 3× repeat.

#### `V17` — Jalur Legacy FP16 (`-DUSE_BF16=OFF`, `sm_75`)
- **Fokus:** Memastikan seluruh kode baru (`Opt #1` `attn_kernels.cuh`, `Opt #2` `muon_cuda.cuh` cabang FP32 `muon_ns_t = float`, `Opt #3` `train_step.cuh`) terkompilasi dan lulus `grad_check` pada arsitektur Turing `sm_75` (`!USE_BF16`, dynamic loss scaling).
- **Minimal GPU:** **1× RTX 2080 Ti 11 GB** (`\$0.0814/hr`, ~15 menit = **`\$0.03`**).
- **Expected Outcome:** Build `-DUSE_BF16=OFF -DUSE_FP8=OFF` sukses `rc=0`; `grad_check` FP16 PASS (khususnya `TEST 19`, `TEST 21` FP32 NS, `TEST 24/25/26`).

#### `V18` — Resolusi 2 Legacy Check `grad_check` (`TEST 22` FP8 2-Layer & `TEST 23` `min_max_fp16` di `sm_120`)
- **Fokus:** Memastikan `grad_check` mencapai **100% 0 FAIL** bersih pada Blackwell `sm_120` (bukan "2 legacy failures"), dengan memverifikasi apakah `TEST 23` `min_max_fp16` disebabkan oleh `-use_fast_math` pada komparasi `NaN`/`Inf` dan apakah `TEST 22` disebabkan toleransi BF16+FP8 2-layer atau amax scaling di `sm_120`.
- **Minimal GPU:** Dijalankan langsung di dalam sesi **Stage 1 (`1× RTX 5090 32 GB`)** tanpa menyewa GPU tambahan.

---

## 4. Ringkasan Keterkaitan Lintas-Plan yang Diuji

| Pasangan Plan / Optimasi | Risiko Jika Salah | Diverifikasi di Item |
|---|---|---|
| `PLAN_01` ↔ `PLAN_03` | `--resume` memutus Stage 3 (`P3-C1`), early-exit menulis `_final` palsu & exit `0` (`P1-H2`/`P3-C2`), pending-gate theta salah (`P1-H4`), deadlock DDP `crossed_boundary` (`P1-H5`) | `V04`, `V05`, `V07`, `V11` |
| `PLAN_01` ↔ `Opt #3` | `probe_vram_for_context` *false fail* saat phase switch pada `--grad_ckpt selective` | `V04`, `V13`, `V14`, `V15` |
| `PLAN_02` ↔ `PLAN_01/03/06` | Ketidakcocokan ID `BOS=0/EOS=4/PAD=15` v10 atau SHA tokenizer memutus loader GPU & `run_agent_cli.py` | `V06`, `V12` |
| `PLAN_03` ↔ `Opt #1` | `doc_ids_monotonic=true` salah memotong batas `PairSpan` atau rusak pada `-1` tail padding | `V02`, `V03`, `V07` |
| `PLAN_03` ↔ `PLAN_05` | `--enable_token_cache` mengubah replay urutanCLKT, `check_clkt_quotas_phase` deadlock DDP (`P3-H3`), gagal simpan melompati log `bench_jsonl` (`P5-H4`) | `V07`, `V10`, `V11` |
| `PLAN_05` ↔ `PLAN_06` | `infer_gpu.py` membuang `<|think|>` (`P6-M9`) merusak `parse_tool_call()`, teardown DDP SFT tanpa `cuda::sync()` (`P5-M8`) | `V08`, `V09`, `V11`, `V12` |
| `Opt #1` + `Opt #2` + `Opt #3` ↔ `1B Default` | Perubahan default full-training 1B (semua flag baru wajib opt-in kecuali `Opt #1/#2` yang mathematically equivalent & `0` extra VRAM) | `V02`, `V10`, `V13`, `V14`, `V15` |

---

## 5. Estimasi Budget (3 Pilihan Paket — Harga Live Vast.ai 2 Jan 2027)

> [!TIP]
> **Penghematan Overhead:** Karena kita sudah memakai pola **355 KB code overlay (`--no-xattrs`) + remote `git clone --depth 1` + `--bench_jsonl` (skip save 2.7 GB & NTP eval)**, waktu startup + build per GPU hanya `~2–3 menit`, bukan 10+ menit!

### Paket 1 — **Hemat / Core Correctness + 5090 Proof** (~`\$0.45 – \$0.65`)
Mencakup **~85% seluruh item** (`V01`–`V13`, `V18`) — cukup untuk memverifikasi seluruh `PLAN_01`–`PLAN_06`, `nvcc`, DDP 2-GPU, dan bukti live `Opt #1/#2` di `RTX 5090`.

| Stage | GPU Minimal | Tarif Live | Item yang Diuji | Est. Durasi (incl. boot+build) | Est. Biaya |
|---|---|---:|---|---:|---:|
| **Stage 1** | 1× RTX 5090 32 GB | `\$0.4009/hr` | `V01`, `V02`, `V03`, `V04`, `V05`, `V06`, `V07`, `V08`, `V09`, `V10`, `V12`, `V13`, `V18` | 30–38 menit | `\$0.20 – \$0.26` |
| **Stage 2** | 2× RTX 4090 24 GB *(atau 2× 3090 `\$0.326/hr` non-FP8)* | `\$0.6194/hr` | `V11` (Full NCCL DDP: `PLAN_01/03/05` + `train_sft_cuda` DDP) | 15–18 menit | `\$0.16 – \$0.19` *(atau `\$0.10` di 2× 3090)* |
| **Buffer** | Cadangan debug/re-run (~25%) | — | Perbaikan bila ada 1–2 item FAIL di Stage 1/2 | — | `\$0.10 – \$0.20` |
| **TOTAL PAKET 1** | **2 GPU sekuensial** | — | **14 item verifikasi** | **~45–56 menit** | **`\$0.45 – \$0.65`** *(top-up minimal ~\$1)* |

---

### Paket 2 — **Rekomendasi Utama: Full Verification + Complete Benchmark A/B (`4K → 128K`)** (~`\$1.00 – \$1.35`) ⭐
Mencakup **100% verifikasi fungsional `PLAN_01–06` + bukti benchmark langsung pada KETIGA GPU pemenang 27 Des (`5090 32G`, `4090 48G`, `PRO 6000 96G`)** termasuk bukti penuh **`Opt #1` (`32K/64K/128K`)**, **`Opt #2` (Muon)**, dan **`Opt #3` (`selective` di 48 GB & 96 GB)**!

| Stage | GPU Minimal | Tarif Live | Item yang Diuji | Est. Durasi | Est. Biaya |
|---|---|---:|---|---:|---:|
| **Stage 1** | 1× RTX 5090 32 GB | `\$0.4009/hr` | `V01`–`V10`, `V12`, `V13`, `V18` | 30–38 menit | `\$0.20 – \$0.26` |
| **Stage 2** | 2× RTX 4090 24 GB | `\$0.6194/hr` | `V11` (NCCL DDP FP8 `PLAN_01/03/05` + SFT DDP) | 15–18 menit | `\$0.16 – \$0.19` |
| **Stage 3** | 1× RTX 4090 48 GB (`450W`) | `\$0.4322–\$0.60/hr` | `V14` (`1.374B` `4K B=24`, `32K B=3`, `64K B=1` + `Opt #3 selective/swa` di `32K B=1`) | 18–24 menit | `\$0.16 – \$0.24` |
| **Stage 4** | 1× RTX PRO 6000 Max-Q 96 GB | `\$1.14–\$1.17/hr` | `V15` (`1.374B` `128K B=2` + `H2D 1MiB split` + `Opt #3 selective` arena `78 GB` `4K B=12` & `16K B=2`) | 12–16 menit | `\$0.23 – \$0.32` |
| **Buffer** | Cadangan debug/re-run (~25%) | — | Perbaikan bila ada item FAIL sebelum naik ke PRO 6000 | — | `\$0.25 – \$0.34` |
| **TOTAL PAKET 2** | **4 GPU sekuensial** | — | **16 item (`V01`–`V15`, `V18`)** | **~75–96 menit** | **`\$1.00 – \$1.35`** *(top-up ideal ~\$2)* |

---

### Paket 3 — **Full Production Sign-Off (`+ 1.374B DDP 2-GPU + 3× Paired Bench + Legacy FP16 sm_75`)** (~`\$1.85 – \$2.45`)
Semua item **Paket 2**, ditambah `V16` (`1.374B` DDP penuh + promosi formal `PLAN_05` §8) dan `V17` (`!USE_BF16` FP16 Turing).

| Tambahan di atas Paket 2 | GPU Minimal | Tarif Live | Item yang Diuji | Est. Durasi | Est. Biaya |
|---|---|---:|---|---:|---:|
| **Stage 5a** | 2× RTX 5090 32 GB | `\$1.0681/hr` | `V16` (`1.374B` DDP 2-GPU + `3×` paired repeat `bench_committed.py`) | 22–30 menit | `\$0.40 – \$0.54` |
| **Stage 5b** | 1× RTX 2080 Ti 11 GB | `\$0.0814/hr` | `V17` (`-DUSE_BF16=OFF` `sm_75` build + `grad_check` FP16/FP32-NS) | 12–16 menit | `\$0.02 – \$0.03` |
| **Buffer Tambahan** | — | — | Cadangan retry DDP 1.37B | — | `\$0.20 – \$0.30` |
| **TOTAL PAKET 3** | **6 GPU sekuensial** | — | **Semua 18 item (`V01`–`V18`)** | **~110–142 menit** | **`\$1.85 – \$2.45`** *(top-up ideal ~\$3)* |

---

## 6. Protokol Eksekusi Aman (Anti-Bocor Saldo)
1. **Satu GPU aktif per waktu** + `trap 'yes | vastai destroy instance "$CID"' EXIT` wajib di setiap skrip driver.
2. **Jangan pernah mengandalkan timer / sleep panjang** — pantau log live step-by-step via SSH atau `bench_jsonl`; jika SSH > 180s atau step hang > `timeout`, hancurkan seketika.
3. **Fail-Fast Fix Cycle:** Bila Stage 1 (`\$0.40/hr`) menemukan bug, instance langsung di-destroy → perbaiki kode di Mac → jalankan seluruh unit test CPU (`test_throughput_host`, `test_curriculum`, `test_clkt_packer`, `unittest`) → baru sewa lagi untuk re-verify. Jangan pernah *debugging* interaktif di atas instance PRO 6000 (`\$1.17/hr`).
4. **Konfirmasi akhir tiap stage:** Wajib menjalankan `vastai show instances` (`Total: 0 instances`) dan mencatat sisa saldo sebelum pindah ke stage berikutnya.
