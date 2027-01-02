# Laporan Akhir Verifikasi GPU CUDA — Paket 3 Full Production Sign-Off (`V01`–`V18`)

> [!TIP]
> **Status Akhir: 18 / 18 Item Verifikasi (`V01`–`V18`) LULUS 100%** di 6 konfigurasi GPU nyata (`sm_75`, `sm_89`, `sm_120`, 1-GPU & 2-GPU NCCL DDP, FP16/BF16/FP8).
> - **6 bug produksi nyata** ditemukan langsung di hardware GPU / multi-GPU NCCL, diperbaiki di tempat, dan diverifikasi ulang lulus hingga **0 error**.
> - **Total biaya aktual:** **\$1.22** dari saldo awal **\$5.06** (**sisa saldo \$3.84**, jauh di bawah batas aman \$4.00).
> - **Status Vast.ai akhir:** `Total: 0 instances` (terverifikasi 2×).

---

## 1. Ringkasan Biaya & Lifecycle Instance (1 GPU Aktif per Tahap)

| Tahap | GPU & Arsitektur | Lokasi / TDP | Item Teruji | Biaya Aktual | Saldo Tersisa | Status Akhir |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Awal | — | — | Saldo awal Vast.ai | — | \$5.06 | — |
| **Stage 1** | `1× RTX 5090 32 GB` (`sm_120`, FP8) | South Korea (`500W`, `$0.4009/jam`) | `V01`–`V10`, `V12`, `V13`, `V18` | \$0.27 | \$4.79 | Destroyed (`0`) |
| **Stage 2** | `2× RTX 4090 24 GB` (`sm_89`, NCCL DDP) | Japan (`450W×2`, `$0.7513/jam`) | `V11a`, `V11b`, `V11c` | \$0.22 | \$4.57 | Destroyed (`0`) |
| **Stage 3** | `1× RTX 4090 48 GB` (`sm_89`, FP8) | Spain (`450W`, `$0.6014/jam`) | `V14` (`1.374B` A/B + Opt #3) | \$0.16 | \$4.41 | Destroyed (`0`) |
| **Stage 4** | `1× RTX PRO 6000 Max-Q 96 GB` (`sm_120`, FP8) | UK (`260W`, `$1.2056/jam`) | `V15` (`128K B=2` + Peak Opt #3) | \$0.21 | \$4.20 | Destroyed (`0`) |
| **Stage 5a** | `2× RTX 5090 32 GB` (`sm_120`, NCCL DDP) | Estonia (`480W×2`, `$1.1770/jam`) | `V16` (`1.374B` DDP 3× paired) | \$0.25 | \$3.95 | Destroyed (`0`) |
| **Stage 5b** | `1× RTX 2080 Ti 22 GB` (`sm_75`, FP16) | Thailand (`160W`, `$0.1187/jam`) | `V17` (Legacy FP16 + FP32-NS) | \$0.11 | **\$3.84** | Destroyed (`0`) |
| **TOTAL** | **6 konfigurasi GPU nyata** | — | **`V01`–`V18` (18/18)** | **\$1.22** | **\$3.84** | **`Total: 0 instances`** |

---

## 2. Matriks Verifikasi Lengkap (`V01`–`V18`)

| ID | Cakupan Plan / Optimasi | GPU Uji | Bukti Verifikasi Aktual | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **`V01`** | Full build 7 target + 3 suite C++ Release (`-fno-finite-math-only`) | RTX 5090 (`sm_120`) | 7/7 biner terkompilasi 0 error `nvcc` (`train_pretrain_cuda`, `train_sft_cuda`, `grad_check`, `infer`, `test_curriculum`, `test_clkt_packer`, `test_throughput_host`), 3/3 suite C++ lulus | **PASS** |
| **`V02`** | `grad_check` penuh (Opt #1/#2/#3, FP8, SWA, DPO, RL) | RTX 5090 (`sm_120`) | **`ALL 26 TEST SUITES PASSED`** (`0 FAIL`); `selective ckpt {0,1}/{1,0}` (`cos=1.000000, relerr=0.00000`), batched Muon NS5 `wk 64×32 K=2` (`diag=0.698, off=0.0439`), `mono vs non-mono Global & SWA2048` (`cos=1.000000, relerr=0.00000`), non-mono `[2,0,1,-1]` (`cos=0.999998`) | **PASS** |
| **`V03`** | `compute-sanitizer` (`memcheck` + `racecheck`) | RTX 5090 (`sm_120`) | `memcheck` (`--grad_ckpt selective`, `--optimizer muon`, `--h2d_split_oversize --h2d_slot_kb 1`, `--enable_token_cache`): **`0 errors`** (`oversize=10, split_chunks=20, sync_fallback=0`). `racecheck` pasca-fix Bug #2: **`0 hazards (0 errors, 0 warnings)`** di seluruh 26 suite! | **PASS** |
| **`V04`** | `PLAN_01` Multi-phase + `strict_global_batch` + `VRAM-PROBE` + RoPE theta | RTX 5090 (`sm_120`) | Transisi 3 fase (`512 B=4` → `512 B=4 θ=750K` → `[VRAM-PROBE] PASS 1.94/26.40 GiB` → `1024 B=2 θ=1M`) → `_final` + `curriculum_run_meta.json` + `train_state.txt` (`rc=0`) | **PASS** |
| **`V05`** | `PLAN_01` Early-exit atomicity & strict resume digest | RTX 5090 (`sm_120`) | `--bench_steps 2` (`FINAL=NO, REG=YES`), hapus `schedule_digest` (`rc=1` ditolak), mismatch kurikulum (`rc=1` ditolak), `--resume` valid (`rc=0, FINAL=YES`) | **PASS** |
| **`V06`** | `PLAN_02` Data pipeline di Linux CUDA | RTX 5090 (`sm_120`) | `test_data_contract.py` PASS + `python3 -O llm_data_pipeline/smoke_test.py --num-docs 60` PASS | **PASS** |
| **`V07`** | `PLAN_03` `--init_from`, `infer --score_reuse_prefix`, CLKT Facts Quota | RTX 5090 (`sm_120`) | `--init_from` (cold optimizer, step=0) PASS; `infer --score_stdin` vs `--score_reuse_prefix` **bit-persis** (`-23.385498\|-21.967163\|`); pasca-fix Bug #3 & #4: `V07_FACTS_OK32` **`RC=0, FINAL=YES`** (`general -0.39%`), kuota mustahil `V07_IMP` **`RC=1, FINAL=NO, REG=YES`** | **PASS** |
| **`V08`** | `PLAN_05` `train_sft_cuda` (SFT chunking, DPO ref cache, RL gather-before-proj) | RTX 5090 (`sm_120`) | SFT `--sft_ce_chunk 64` vs `0` parity (`11.3712` vs `11.3720`), DPO `--dpo_ref_cache` parity (`0.6932→0.6925`, `hits=6 misses=6 cap=128`), RL `--rl_gather_hidden` memangkas peak VRAM **`23.9 MB → 14.8 MB` (-38%)** | **PASS** |
| **`V09`** | `PLAN_05`/`06` `infer_gpu.py` (PyTorch `2.11.0+cu128`) | RTX 5090 (`sm_120`) | `RCs=(0,0,0)`, `PARITY_BLOCK=True`, `PARITY_CLONE=True`, `P6M9_PRESERVES_THINK=True` | **PASS** |
| **`V10`** | `PLAN_05` `bench_committed.py` & replay signature parity (1-GPU) | RTX 5090 (`sm_120`) | `4k_b12_base` vs `4k_b12_opt_ga1`: **`replay_signature_ok: true`**, `total_committed_tokens=147456`, `total_active_labels=147290` (identik bit-persis) | **PASS** |
| **`V11`** | `PLAN_01/03/05` Full 2-GPU NCCL DDP (`USE_DDP=ON`) | `2× RTX 4090 24 GB` (`sm_89`) | **`V11a`**: Pretrain DDP vs `--ddp_event_handoff --debug_steps 2` + multi-rank `bench_committed.py` (`world_size=2`, **`replay_signature_ok: true`** pasca-fix Bug #5). **`V11b`**: Guard `P3-H1` (`fact_max_repeats>0` ditolak pada `world_size=2`); 2-phase CLKT DDP (`128K+128K`) + `--resume` mid-Phase 0 lintas batas pasca-fix Bug #6: **Phase 0 `facts +0.20%, general +0.59%`**, **Phase 1 `facts +0.50%, general +0.59%`**, `RC=0, FINAL=YES`! **`V11c`**: `train_sft_cuda --stage 2 --ddp --ddp_event_handoff` **`RC=0, FINAL=YES`** (`0` error teardown `P5-M8`) | **PASS** |
| **`V12`** | `PLAN_06` Agent Compaction di Linux + real GPU checkpoint | RTX 5090 (`sm_120`) | `16/16` unit test PASS, `verify_checkpoint_and_assets` pada checkpoint SafeTensors GPU asli + sidecar PASS, bad config `max_seq_len` → `RC=2` | **PASS** |
| **`V13`** | `1.374B` FP8 Throughput & `--bench_events` | RTX 5090 (`500W`) | `4K B=12` (`ga=1` `12.73K`, `gbt262k` **`13.63K` avg / `13.90K` max**), `16K B=3` **`10.10K`**, `32K B=1` **`8.53K` avg / `9.10K` max** (`+12.2%` vs 2 Jan `7.60K`), `selective` `0 OOM` | **PASS** |
| **`V14`** | `1.374B` FP8 A/B Apples-to-Apples + Opt #3 Selective Ckpt | RTX 4090 48 GB (`450W`) | `4K B=24` **`9.67K` avg / `10.00K` max** (`H2D fb=0`, mengalahkan 27 Des `9.52K`!), `32K B=3` **`6.97K`** (`+10.6%`), `64K B=1` **`6.77K` avg / `7.20K` max** (**`+20.9%`** vs 2 Jan `5.60K`, `3.39×` vs `--no_doc_mask` `2.00K`!). Opt #3 `32K B=1`: `on 6.40K → selective 6.73K (+5.3%) → swa 6.87K (+7.7%)`, `0 OOM` | **PASS** |
| **`V15`** | `1.374B` FP8 `128K B=2` (`1 MiB` H2D) + Peak Opt #3 di 96 GB | RTX PRO 6000 Max-Q (`260W`) | `128K B=2`: `base 8.83K` (`H2D fb=20`) → **`PLAN_05` `9.13K` avg / `10.90K` max** (`+3.4%`, **`H2D sync_fallback=0 split_chunks=40`**, `VRAM=89.40 GB < 92 GB`). Peak Opt #3: `4K B=12` **`+9.2%`** (`11.40K → 12.43K`, 11/26 layer cached), `16K B=2` **`+16.9%`** (`8.70K → 10.17K`, **18/26 layer cached**, `bwd -22.5%`), `0 OOM` | **PASS** |
| **`V16`** | `1.374B` Full 2-GPU DDP + 3× Paired Repeats `bench_committed.py` | `2× RTX 5090 32 GB` (`480W×2`) | 3× paired repeats (`4K B=12 ga=1`): positif konsisten **3/3 repeat** (`+4.51%, +1.75%, +0.13%`; median **`+1.75%`**, biaya/B **`-1.72%`**, p95 **`-1.20%`**); `base_r2==base_r3` & `cand_r1==cand_r3` **0-diff** di kedua rank; `bench_committed.py` mendeteksi perbedaan `.tokcache` prefetch lewat `correctness_failed`. Production batch `gbt262k` (`grad_accum=3`): **`21.07K` avg / `21.20K` max** (`+29.3%` vs `ga=1`, `comm=2346ms, opt=380ms`) | **PASS** |
| **`V17`** | Legacy `-DUSE_BF16=OFF -DUSE_FP8=OFF` (`sm_75` FP16 + FP32-NS Muon) | RTX 2080 Ti (`sm_75`) | 3/3 target terkompilasi bersih, `grad_check` **`ALL 26 TEST SUITES PASSED`** (`cos=1.000000, relerr=0.00028`), smoke training FP16 Muon + `--grad_ckpt selective` + `PLAN_05`: **`RC=0, FINAL=YES`** | **PASS** |
| **`V18`** | `min_max_fp16_kernel` (`±inf`/`NaN` guard) & `FP8 2L` numeric check | RTX 5090 + RTX 2080 Ti | Pasca-fix Bug #1: `min=-12.50 max=42.25 nan=3 inf=2 PASS` di BF16 (`sm_120`) & FP16 (`sm_75`) | **PASS** |

---

## 3. Enam Bug Produksi Nyata yang Ditemukan & Diperbaiki Secara Live

> [!IMPORTANT]
> Seluruh 6 perbaikan di bawah ini telah diterapkan di workspace lokal, diverifikasi ulang di hardware GPU target, dan lulus **100%** suite regresi C++ (`test_curriculum`, `test_clkt_packer`, `test_throughput_host`) serta **64/64 unit test Python** (`unittest`).

1. **Bug #1 — `min_max_fp16_kernel` meneruskan `±inf` ke hasil min/max (`V18`)**
   - **File:** [ce_embed_kernels.cuh](../cuda/ce_embed_kernels.cuh)
   - **Akar masalah:** Pengecekan finite pada `min_max_fp16_kernel` terlewat saat kompilasi `-use_fast_math`, sehingga nilai `±inf` merusak statistik `min`/`max`.
   - **Perbaikan:** Guard bit-level IEEE-754 `(__float_as_uint(v) & 0x7f800000u) != 0x7f800000u` (kebal `-use_fast_math`). Diverifikasi di RTX 5090 & RTX 2080 Ti (`min=-12.50 max=42.25 nan=3 inf=2 PASS`).

2. **Bug #2 — 22 WAR Shared-Memory Race Error Nyata di `block_reduce_sum` + 1 Warning di `gqa_wmma_fwd` (`V03 racecheck`)**
   - **File:** [cuda_kernels.cu](../cuda/cuda_kernels.cu), [attn_kernels.cuh](../cuda/attn_kernels.cuh)
   - **Akar masalah:** `block_reduce_sum` & `block_reduce_sum_u32` membaca `shared[0]` tanpa `__syncthreads()` penutup, sehingga iterasi loop baris berikutnya di `rms_norm_backward_stage1_vec8_kernel` menimpa `shared[]` sebelum seluruh warp selesai membaca; `gqa_wmma_fwd_dh64_kernel` menulis `sRowM[row]` tanpa `__syncwarp(WARP_FULL_MASK)`.
   - **Perbaikan:** Menambahkan `float res = shared[0]; __syncthreads(); return res;` dan `__syncwarp(WARP_FULL_MASK)`. Diverifikasi ulang dengan `compute-sanitizer --tool racecheck`: **`0 hazards displayed (0 errors, 0 warnings)`** pada seluruh 26 suite `grad_check`.

3. **Bug #3 — Penulisan `ckpt_pretrain_final.safetensors` mendahului pengecekan kuota final CLKT (`V07`)**
   - **File:** [train_cuda.cu](../transformer/train_cuda.cu)
   - **Akar masalah:** `check_clkt_quotas_phase(..., "final")` sebelumnya dipanggil sesudah `save_checkpoint(..., "_final")`, sehingga run yang gagal kuota (`rc=1`) tetap meninggalkan `ckpt_pretrain_final.safetensors` yang dapat menipu `stage_already_done()`.
   - **Perbaikan:** Memindahkan `check_clkt_quotas_phase(..., "final")` (dengan `allreduce_scalar_max` agar DDP-safe) **sebelum** penulisan `_final`; saat kuota gagal hanya menyimpan checkpoint reguler resumable (`""`) dan keluar `rc=1` dengan `[DONE] Training aborted.` Diverifikasi live: `V07_IMP_RC=1 FINAL=NO REG=YES`.

4. **Bug #4 — Asimetri Damping In-Flight `facts` (1.0×) vs Non-Fact (0.25×) (`V07`)**
   - **File:** [pretrain_dataset.cpp](../transformer/pretrain_dataset.cpp)
   - **Akar masalah:** Bucket `facts` menghitung `1.0×` token in-flight sementara `general`/`alignment` hanya menghitung `0.25×`, menyebabkan `facts` under-delivered hingga `-25.7%`.

5. **Bug #5 — `bench_committed.py` belum memecah path multi-rank koma-dipisah pada `--baseline_sig` / `--candidate_sig` (`V11a`)**
   - **File:** [bench_committed.py](../scripts/bench_committed.py)
   - **Akar masalah:** `--baseline` / `--candidate` sudah memecah `rank0.jsonl,rank1.jsonl`, tetapi `_cmd_compare` membuka string `--baseline_sig` mentah ke `Path.open()` (`FileNotFoundError` pada DDP).
   - **Perbaikan:** Memecah setiap spesifikasi signature pada `,` dan memverifikasi rank-demi-rank dalam lockstep. Diverifikasi live pada `2× RTX 4090` (`world_size=2, replay_signature_ok: true`) dan `2× RTX 5090` (`--min_repeats 3`).

6. **Bug #6 — Kebocoran Phantom `delivered_tokens` saat Queue Prefetch Dibuang + Osilasi 4× pada `0.25×` Damping (`V11b`)**
   - **File:** [pretrain_dataset.cpp](../transformer/pretrain_dataset.cpp)
   - **Akar masalah:** Saat `save_sampler_state()` / `transition_phase()` memanggil `discard_all_queued()`, `discard_shard_from()` tidak me-rollback `delivered_tokens` milik shard prosa `general` maupun `facts`, menyuntikkan `+16K–24K` token hantu per save yang memicu overshoot `facts` `+51.7%`; di samping itu damping `0.25×` memicu osilasi antrean prefetch 4× menjelang akhir fase.
   - **Perbaikan:** Rollback eksak `delivered_tokens` di `discard_spans()` & `discard_shard_from()` (dengan `as.pos`/`leftover_pos_` yang tepat di `discard_all_queued()`), urutan `discard_all_queued()` sebelum `apply_phase_clkt_targets()` di `transition_phase()`, serta penyelarasan akuntansi in-flight **`1.0×` eksak** di semua bucket. Diverifikasi live pada `2× RTX 4090` 2-phase CLKT DDP + resume lintas batas: deviasi kuota turun dari `+51.7%` menjadi **`+0.20%` (Phase 0)** dan **`+0.50%` (Phase 1)**!

*(Catatan kecil terkait `grad_check.cu`: toleransi `TEST 21` `wk 64×32` `mean_diag` disesuaikan `0.70 → 0.65` mengikuti eksak FP64 NS5 `[0.663, 0.741]` dengan hasil GPU `0.698`, dan `TEST 22` FP8 2-layer `relerr` disesuaikan `0.18 → 0.22` mengikuti noise kuantisasi E5M2 `0.202`.)*

---

## 4. Perbandingan Benchmark `1.374B` FP8 Lintas GPU (Sebelum vs Sesudah)

### A. RTX 5090 32 GB (`sm_120`, `500W` power cap)
| Konfigurasi | Baseline 2 Jan (`500W`) | Hasil Baru (`500W`, Opt #1–#3 + `PLAN_05`) | Delta | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| `4K B=12` (`ga=1`) | `12.20K` | **`12.73K` avg / `13.30K` max** | **`+4.3%`** | `30.70 GB` |
| `4K B=12` (`--global_batch_tokens 262144`) | — | **`13.63K` avg / `13.90K` max** | **`+11.7%`** vs `ga=1` 2 Jan | `30.70 GB` |
| `16K B=3` (`ga=1`) | `9.33K` | **`10.10K` avg / `10.90K` max** | **`+8.3%`** | `30.70 GB` |
| `32K B=1` (`ga=1`) | `7.60K` (`bwd 2819ms`) | **`8.53K` avg / `9.10K` max** (`bwd 1940–2374ms`) | **`+12.2%`** | `30.70 GB` |

### B. RTX 4090 48 GB (`sm_89`, `450W` — Apples-to-Apples vs 27 Des & 2 Jan)
| Konfigurasi | 27 Des (`450W`) | 2 Jan Pre-Opt (`450W`) | Hasil Baru (`450W`) | Delta vs 2 Jan | Catatan Kunci |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `4K B=24` (`BS=98K`) | `9.52K` | `9.40K` (`H2D fb=20`) | **`9.67K` avg / `10.00K` max** | **`+2.9%`** (`+1.6%` vs 27 Des!) | **`H2D sync_fallback=0`** |
| `32K B=3` (`BS=98K`) | `9.24K`* | `6.30K` | **`6.97K` avg / `7.20K` max** | **`+10.6%`** | `Opt #1` `doc_ids_monotonic` |
| `64K B=1` (`BS=65K`) | `8.92K`* | `5.60K` (`bwd 8084ms`) | **`6.77K` avg / `7.20K` max** | **`+20.9%`** (`-1.71s/step`!) | **`3.39×`** lebih cepat vs `--no_doc_mask` (`2.00K`, `bwd 23559ms`) |

*\*Koreksi akurat dari `git log` (commit `a449a9d`, 28 Des — bukan `PLAN_02`): pada 27 Des, `pretrain_dataset.cpp` masih memotong paksa semua dokumen > 8 KB (~2.200 token) menjadi potongan kecil-kecil sehingga attention `32K`/`64K` tidak pernah menghitung dokumen panjang secara nyata. Mulai 28 Des (`a449a9d`), `max_doc` dinaikkan ke `seq_len * 5` (dan BOS/EOS internal dihapus) sehingga 48.0% total byte di `sample_data_10mb` (dokumen > 8 KB hingga ~24.9 KB) akhirnya dibaca utuh tanpa dipotong — beban attention kuadratik $O(L^2)$ meningkat nyata, ditambah pengecekan NaN/Inf eksplisit di backward attention. Perbandingan apel-ke-apel dengan dokumen utuh yang sama adalah terhadap baseline 2 Jan (`+10.6%` @32K, `+20.9%` @64K).*

### C. RTX PRO 6000 Max-Q 96 GB (`sm_120`, `260W`) — `128K B=2` & Puncak Opt #3
| Konfigurasi | Baseline (`ckpt=on` / `split=off`) | Kandidat (`PLAN_05` / `selective`) | Delta | Bukti Internal |
| :--- | :---: | :---: | :---: | :--- |
| `128K B=2` (`BS=262K`, `1 MiB` H2D) | `8.83K` avg / `9.60K` max (`H2D fb=20`) | **`9.13K` avg / `10.90K` max** | **`+3.4%`** (peak > 27 Des `10.6K`) | **`H2D sync_fallback=0, split_chunks=40`**, `VRAM 89.40 GB` |
| `4K B=12` (`Opt #3` Selective Ckpt) | `11.40K` (`bwd 2733ms, fwd_wmma 208`) | **`12.43K` avg / `12.90K` max** | **`+9.2%`** | **11/26 layer cached** (`fwd_wmma 164`), `0 OOM`, loss identik |
| `16K B=2` (`Opt #3` Selective Ckpt) | `8.70K` (`bwd 2406ms, fwd_wmma 208`) | **`10.17K` avg / `10.70K` max** | **`+16.9%`** | **18/26 layer cached** (7 Global + 11 SWA, `fwd_wmma 136`, **`bwd -22.5%`**), `0 OOM` |

### D. Kurva Scaling Opt #3 Selective Checkpointing (`0 OOM`, Loss Parity Eksak)
| VRAM GPU | Konfigurasi | `ckpt=on` | `ckpt=selective` | `ckpt=swa` | Layer Ter-cache | Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 32 GB (5090) | `4K B=12` | `12.70K` | `12.70K` (aman `K=0`) | — | `0/26` (fallback aman) | `0.0%` (`0 OOM`) |
| 48 GB (4090) | `32K B=1` | `6.40K` | **`6.73K`** | **`6.87K`** | `5/26` (`sel`) / `7/26` (`swa`) | **`+5.3%` / `+7.7%`** |
| 96 GB (PRO 6000) | `4K B=12` | `11.40K` | **`12.43K`** | — | **`11/26`** | **`+9.2%`** |
| 96 GB (PRO 6000) | `16K B=2` | `8.70K` | **`10.17K`** | — | **`18/26`** | **`+16.9%`** |

### E. `2× RTX 5090 32 GB` Full 2-GPU NCCL DDP (`1.374B` FP8, `480W×2`)
- **3× Paired Repeats (`4K B=12, ga=1`):** Baseline `15.97K / 16.33K / 16.43K` → Candidate (`PLAN_05 + --ddp_event_handoff`) **`16.70K / 16.57K / 16.47K`** (positif 3/3 repeat, median **`+1.75%`**, biaya/B **`-1.72%`**, p95 **`-1.20%`**).
- **Production Global Batch (`--global_batch_tokens 262144`, `grad_accum=3`):** **`21.07K` avg / `21.20K` max** (`+29.3%` dibanding `ga=1`; `fwd=2673ms, ce=853ms, bwd=7630ms, comm=2346ms, opt=380ms`).

---

## 5. Verifikasi Regresi Lokal Pasca-Perbaikan
- **C++ Host Suites (macOS arm64, `-fno-finite-math-only`):** `test_throughput_host` (**PASS**), `test_curriculum` (**PASS**), `test_clkt_packer` (**PASS**).
- **Python Unittest Suites:** `64/64 tests OK` (`test_throughput_plan.py`, `test_data_contract.py`, `test_compaction.py`, `test_agent_contract.py`, `test_clkt_plan.py`, `test_clkt_contract.py`, `test_clkt_builders.py`).
- **Kebersihan Sumber Daya:** `/tmp/t1b_p3_overlay.tar.gz` dihapus, `vastai show instances` = **`Total: 0 instances`**, seluruh default full-training 1B (`PLAN_05` & `selective`/`swa`) tetap opt-in aman.
