# PLAN — Tier A `1.37B` (`V = 98,304`, `180B` Token, 6 Bahasa, All-Latest 2025–2026, Zero Distillation)

Rencana final untuk **Tier A (`1,373.7M` parameter)** dengan dukungan penuh **6 bahasa (`EN, JA, ID, KO, ZH, AR`)**, **seluruh 6 rumpun ilmu (OECD/UNESCO)**, **seluruh 14+ stack pemrograman sampai versi terbaru 2025–2026**, dan **100% Zero Distillation** (tanpa output sintetik dari LLM *teacher*).

---

## 1. Spesifikasi Arsitektur (`config_1b.json` & `config_pretrain.json`)

| Parameter | Nilai | Catatan |
|---|---|---|
| `vocab_size` (`V`) | `98,304` | BPE 6-bahasa (`vocab_10` + `bpe_v10.bin`): Latin, Kana/Kanji, Hangul, Hanzi, Arab + Code/LaTeX |
| `d_model` (`D`) | `2048` | `32 × 64`, tetap masuk fast-path `uint4` RMSNorm (`D <= 2048`) |
| `n_layers` (`L`) | `26` | Hybrid SWA 3:1 (19 local `W=2048` / 7 global) |
| `n_q_heads` / `n_kv_heads` | `32` / `8` | GQA 4:1 (`d_head = 64`, WMMA FlashAttention-2 fast path) |
| `ffn_dim` | `5632` | SwiGLU `2.75 × D` (kelipatan 256) |
| `max_seq_len` | `131,072` (`4K → 128K`) | Dual RoPE (`local=10k`, `global=5M`) + QK-Norm + Weight Tying + Live VRAM OOM Gate |
| **Total Parameter** | **1,373.7M** | `1,172.3M` non-embed + `201.3M` embed (`17.41 GB` VRAM @ `seq=4096` Muon + grad_ckpt) |
| **Target Pretraining** | **180.0B token** | `180×` Chinchilla (`< 1 epoch` unik, Muon + WSD 85% stable / 15% annealing) |

---

## 2. Alokasi Budget `180.0B` Token (Base `D:` + Delta Refresh 2025–2026)

| Komponen Korpus | Base `D:` | Fetch Baru (2010–2026) | Total |
|---|---:|---:|---:|
| 1. Core 6 Languages (`EN, JA, ID, KO, ZH, AR`) | 49.0B | 4.0B | **53.0B** |
| 2. All-Code Lengkap (14+ Stack, terbaru 2025–2026) | 19.5B | **15.0B** | **34.5B** |
| 3. Math, Logic & Formal Proofs (`arXiv 2024–2026` + `Mathlib4`) | 12.0B | 3.0B | **15.0B** |
| 4. Natural Sciences (`PMC-OA S3`, `arXiv`, `bioRxiv/ChemRxiv` 2024–2026) | 18.0B | 4.0B | **22.0B** |
| 5. Applied Sciences (`PMC-OA` klinis, `medRxiv`, `OpenAlex` 2024–2026) | 15.0B | 3.0B | **18.0B** |
| 6. Humanities (`OpenAlex`, `DOAB`, `SEP`, Wiki 2026) | 8.5B | 1.5B | **10.0B** |
| 7. Social Sciences (`arXiv econ/q-fin`, `SocArXiv`, `PsyArXiv` 2024–2026) | 7.5B | 1.5B | **9.0B** |
| 8. Interdisciplinary (`arXiv cs.AI/LG/CL`, bioinfo/iklim 2024–2026) | 4.5B | 1.5B | **6.0B** |
| 9. **Defensive Cybersecurity & CyberLab-6L (6 Bahasa + Code, 2010–2026)** | 2.0B | **3.5B** | **5.5B** |
| 10. Cross-Lingual 6-Lang Bridges (`Wiki QID`, `MDN 4-Way`, `OWASP/ASVS 5.0 6-Lang`, `CyberLab-6L`) | 5.0B | 2.0B | **7.0B** |
| **TOTAL** | **141.0B** | **39.0B** | **180.0B** |

> **Rincian Domain Baru #9 (5.5B Token · 100% Defensive Engineering with Code · Zero Distillation):**
> - **Kode & Aturan Defensif (~2.2B):** OWASP CheatSheetSeries/ASVS 5.0/MASTG/MASVS/Top 10 2010–2025/LLM Top 10 2.0, Semgrep SAST, SigmaHQ SIEM, Falco eBPF, OPA/Rego, Trivy IaC, RustCrypto AEAD/KEM (PQC), Google Tink, OpenSSL docs, serta **CyberLab-6L** (*bounds-checking* C/C++/Go/Rust + YARA/Sigma fixtures).
> - **Structured Defensive Knowledge 6-Bahasa (`Corpus6`, ~2.0B):** 12 sumber terverifikasi berlisensi terbuka (`asvs` 5.0.0 6-bahasa, `kev`, `masvs`, `cwe`, `top10` 2025, `capa`, `sigma`, `ocsf`, `attack` mitigations, `ghsa` fixed patches, `nvd` CVSS 2010–2026, `ctu` flow aggregates — 1,47M baris `train` terkonversi ke 6 bahasa; `validation`/`test` diisolasi penuh untuk evaluasi anti-leakage).
> - **Riset Akademik 6-Bahasa 2010–2026 (~1.3B):** arXiv `cs.CR` (2010–2026) + OpenAlex 6-bahasa (`EN/JA/ID/KO/ZH/AR`) + 55 konsep inti Wikimedia QID 6-bahasa.

---

## 3. Skrip Modular yang Tersedia di `scripts/`

1. **`scripts/fetch_all_code_latest_2026.py`** — Pengambil 3-lapis (*Living Official GitHub Docs + Core Ecosystem + HF Volume*) untuk `Rust` (Edition 2024), `Kotlin/Android` (Kotlin 2.x + Compose M3), `Dart/Flutter` (Dart 3/Flutter 3), `Swift/iOS` (Swift 6 + SwiftUI), `HTML/CSS` (MDN/WHATWG/W3C), serta refresh 2025–2026 untuk `Python 3.13+`, `C++23/26 & LLVM/CCCL`, `Go 1.24+`, `Java 21–25`, `TypeScript 5.x`, dan `Lean4/Mathlib4`.
2. **`scripts/fetch_science_2026_delta.py`** — Pengambil delta riset terbuka 2024–2026 dari **OpenAlex OA** (lintas 6 bahasa `en,ja,id,ko,zh,ar`), **arXiv API**, dan panduan bulk **PMC-OA S3** (`s3://pmc-oa-opendata`, gratis tanpa kredensial AWS).
3. **`scripts/build_crosslingual_bridges_6lang.py`** — Pembangun jembatan lintas-bahasa 100% tulisan manusia (tanpa distillation): pasangan 1-to-1 `mdn/content` ↔ `mdn/translated-content` (`JA/KO/ZH`) dan artikel Wikipedia STEM paralel via **Wikidata QID** lintas `EN/JA/ID/KO/ZH/AR`, dilengkapi *holdout guard* anti-kontaminasi benchmark (`Global-MMLU`, `KMMLU`, `C-Eval`, `JMedBench`, `INCLUDE`).
4. **`scripts/fetch_cybersec_defensive_6lang_2026.py`, `scripts/build_corpus6_defensive.py`, & `scripts/integrate_cyberlab6l_into_180b.py`** — Pipeline **Defensive Cybersecurity & CyberLab-6L** (2010–2026, 6 bahasa + kode C/C++/Go/Rust/YARA/Sigma/Rego/Semgrep, 12 sumber Corpus6 terverifikasi dengan isolasi holdout `validation`/`test`).
5. **`scripts/clean_dedup_corpus_180b.py`, `scripts/scrub_all_prepared_v2.py`, `scripts/final_polish_v21.py`, & `scripts/surgical_scrubber_v3.py`** — Pipeline pembersihan atribut struktural V3 (0% sensor topik/NSFW/bullying, 0 `<|end|>`, 0 distilasi, 0 YAML/Mojibake/odd-fences/duplikat lintas-file).

---

## 4. Continual Learning 2026+ Tanpa Distillation

- **Inferensi (Instan):** RAG / memori lokal disuntikkan ke jendela konteks **`32,768` token**.
- **Sleep-Time Consolidation (Permanen):** Batch dokumen/koreksi baru + **25–30% *experience replay*** → micro-update **LoRA** (`transformer/lora.h`).
- **Stage 5 GRPO (`scripts/rl_verifier.py`):** Verifikasi mandiri deterministik menggunakan compiler nyata (`rustc --edition 2024`, `kotlinc`, `dart analyze`, `swiftc -swift-version 6`, `clang++ -std=c++23`, `go test`, `python3`, `tsc`, HTML5/CSS linter, SymPy/Lean4).
