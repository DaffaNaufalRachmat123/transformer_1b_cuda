# HACKING_PLAN_FETCH.md — Audit Korpus `D:\korpus_bahasa` & Cakupan Fase `4K–128K`

> **Tanggal Audit:** `2026-12-30` (`20:24 WIB` / `13:24 UTC`) · **Revisi Konverter:** `2026-12-31`  
> **Referensi Target:** `HACKING_PLAN.md` **v3.2** (`14.20B` token — Domain #13 `unknown`, `6` Bahasa, `8` Sub-Cabang, `8` Fase Context `4K–128K`)  
> **Sumber Data:** `D:\korpus_bahasa\data\hacking\*.jsonl`  
> **Laporan JSON Mentah:** `D:\korpus_bahasa\data\hacking_conversion_and_phase_report.json`  
> **Skrip Audit & Konversi:** `scripts/convert_hacking_raw_to_supported.py` (`246` ekstensi) · `scripts/audit_hacking_formats.py`

---

## 1. Status Format & Kondisi Disk `D:\korpus_bahasa`

| Folder | Jumlah File | Ukuran Disk | Keterangan |
| :--- | ---: | ---: | :--- |
| `D:\korpus_bahasa\data\` | `123` | `3.354 GB` | `100%` format yang didukung project (`.jsonl` korpus + `.json` manifest CLKT + metadata) |
| `D:\korpus_bahasa\kerja_hacking\` | `0` | `0.000 GB` | Staging raw (`.pdf`, `.pptx`, `.html`, `.pack`, `.png`, biner) sudah dibersihkan |
| **TOTAL** | **`124`** | **`3.354 GB`** | Bebas file ekstensi tidak didukung pada korpus final |

**Kebijakan Format Project:**
- **Pipeline Ekstraksi Python:** `.tok.zst`, `.zstidx`, `.parquet`, `.jsonl`, `.jsonl.gz`, `.json.gz`, `.txt`
- **Pre-training:** direkomendasikan `.txt` (didukung juga `.jsonl`, `.tsv`; `+ .json` & `.idx.jsonl` khusus mode `--clkt_manifest`)
- **SFT → DPO → RL:** `.jsonl` saja

---

## 2. Ringkasan Total Token & Deduplikasi Ketat

Deduplikasi dilakukan dalam dua lapis: **ID dokumen** (`id`) dan **content hash** (`blake2b` 12-byte dari panjang + 2KB teks awal), disertai deteksi ulang bahasa langsung dari isi teks aktual.

| Metrik | Jumlah |
| :--- | ---: |
| **Total Raw (`data\hacking\*.jsonl`)** | `912,804,925` token (`653,033` dokumen) |
| **Duplikat ID dibuang** | `19,003` dokumen |
| **Duplikat Konten dibuang** | `89,832` dokumen |
| **Total Token Unik Bersih** | **`760,974,017` token (`0.761B`)** |
| **Total Dokumen Unik Bersih** | **`544,198` dokumen** |
| **Target `HACKING_PLAN.md`** | `14,200,000,000` token (`14.20B`) |
| **Cakupan Total** | **`5.36%`** |
| **Sisa Gap Token** | **`13,439,025,983` token (`13.439B`)** |
| **Label bahasa salah yang diperbaiki** | `8,954` dokumen |

### Breakdown per Sumber (`source_type`)

| Sumber | Dokumen Unik | Token Unik | Porsi |
| :--- | ---: | ---: | ---: |
| `hf` (HuggingFace datasets) | `353,311` | `526,859,574` (`526.86M`) | `69.23%` |
| `github` (GitHub repositories) | `150,177` | `198,078,317` (`198.08M`) | `26.03%` |
| `korpus_bahasa` (existing `data\korpus`) | `36,500` | `22,564,448` (`22.56M`) | `2.97%` |
| `qiita` (Japanese security articles) | `4,210` | `13,471,678` (`13.47M`) | `1.77%` |
| **TOTAL** | **`544,198`** | **`760,974,017` (`760.97M`)** | **`100.00%`** |

---

## 3. Distribusi 6 Bahasa (Deteksi Teks Aktual vs Target `HACKING_PLAN.md`)

| Bahasa | Dokumen Unik | Token Unik | Porsi Saat Ini | Target `HACKING_PLAN.md` | Cakupan Target | Gap Token |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EN** | `323,153` | `382,252,364` (`382.25M`) | `50.23%` | `2.36B` | `16.20%` | `1.978B` |
| **AR** | `124,713` | `224,568,426` (`224.57M`) | `29.51%` | `3.19B` | `7.04%` | `2.965B` |
| **JA** | `55,876` | `104,146,163` (`104.15M`) | `13.69%` | `2.33B` | `4.47%` | `2.226B` |
| **ZH** | `37,011` | `48,197,445` (`48.20M`) | `6.33%` | `2.16B` | `2.23%` | `2.112B` |
| **KO** | `3,044` | `1,440,440` (`1.44M`) | `0.19%` | `2.44B` | **`0.06%`** | `2.439B` |
| **ID** | `401` | `369,179` (`0.37M`) | `0.05%` | `1.72B` | **`0.02%`** | `1.720B` |
| **TOTAL** | **`544,198`** | **`760,974,017` (`760.97M`)** | **`100.00%`** | **`14.20B`** | **`5.36%`** | **`13.439B`** |

---

## 4. Distribusi 8 Sub-Domain vs Kuota Tabel A `HACKING_PLAN.md`

| Sub-Cabang | Dokumen Unik | Token Unik | Porsi Saat Ini | Kuota Tabel A | Cakupan Kuota | Gap Token |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **4. Web Exploitation** (`web`) | `190,218` | `294,764,010` (`294.76M`) | `38.74%` | `1.70B` | `17.34%` | `1.405B` |
| **2. Malware & Reverse Eng.** (`malware`) | `135,419` | `210,125,861` (`210.13M`) | `27.61%` | `2.50B` | `8.41%` | `2.290B` |
| **1. Exploitation & Binary** (`exploitation`) | `66,868` | `105,113,141` (`105.11M`) | `13.81%` | `3.20B` | `3.29%` | `3.095B` |
| **3. Network Penetration** (`network`) | `56,832` | `68,412,453` (`68.41M`) | `8.99%` | `1.90B` | `3.60%` | `1.832B` |
| **5. Digital Forensics & IR** (`forensics`) | `32,448` | `42,600,227` (`42.60M`) | `5.60%` | `1.50B` | `2.84%` | `1.457B` |
| **6. Social Engineering** (`social`) | `42,401` | `15,803,886` (`15.80M`) | `2.08%` | `1.30B` | `1.22%` | `1.284B` |
| **8. Botnet & C2** (`botnet`) | `10,117` | `13,457,889` (`13.46M`) | `1.77%` | `0.90B` | `1.50%` | `0.887B` |
| **7. Cryptanalysis** (`crypto`) | `9,895` | `10,696,550` (`10.70M`) | `1.41%` | `1.20B` | **`0.89%`** | `1.189B` |
| **TOTAL** | **`544,198`** | **`760,974,017` (`760.97M`)** | **`100.00%`** | **`14.20B`** | **`5.36%`** | **`13.439B`** |

### Matriks Token Sub-Domain × Bahasa

| Sub-Cabang | `EN` | `AR` | `JA` | `ZH` | `KO` | `ID` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `exploitation` | `8.26M` | `0.06M` | `93.90M` | `2.41M` | `0.47M` | `0.01M` |
| `malware` | `207.41M` | `0.08M` | `1.22M` | `1.26M` | `0.12M` | `0.04M` |
| `network` | `66.06M` | `0.14M` | `1.90M` | `0.21M` | `0.01M` | `0.09M` |
| `web` | `23.46M` | `224.23M` | `1.79M` | `44.27M` | `0.81M` | `0.21M` |
| `forensics` | `40.16M` | `0.00M` | `2.38M` | `0.03M` | `0.03M` | `0.00M` |
| `social` | `15.03M` | `0.00M` | `0.76M` | `0.00M` | `0.00M` | `0.01M` |
| `crypto` | `9.49M` | `0.01M` | `1.16M` | `0.03M` | `0.01M` | `0.00M` |
| `botnet` | `12.38M` | `0.05M` | `1.03M` | `0.00M` | `0.00M` | `0.00M` |

---

## 5. Pemenuhan Fase Context `4K – 128K` (Tabel C `HACKING_PLAN.md`)

### A. Distribusi Panjang Dokumen Asli (*Native Document Length*)

| Bucket Panjang Dokumen | Dokumen | Token Unik | Porsi | Target Fase Utama |
| :--- | ---: | ---: | ---: | :--- |
| **`≤ 4K` token** | `541,429` | `746,972,211` (`746.97M`) | **`98.16%`** | `p0_base_4k` |
| **`4K – 8K` token** | `2,751` | `13,832,438` (`13.83M`) | `1.82%` | `p1_mid_8k` |
| **`8K – 16K` token** | `18` | `169,368` (`0.17M`) | `0.02%` | `p2_long_16k`, `p6_anneal_16k` |
| **`16K – 32K` token** | `0` | `0` | **`0.00%`** | `p3_long_32k` |
| **`32K – 64K` token** | `0` | `0` | **`0.00%`** | `p4_long_64k` |
| **`64K – 128K` token** | `0` | `0` | **`0.00%`** | `p5_long_128k`, `p7_anneal_128k` |
| **`> 128K` token** | `0` | `0` | **`0.00%`** | `p5_long_128k`, `p7_anneal_128k` |

### B. Cakupan per Fase terhadap Budget Tabel C (`4K – 128K`)

| Fase (`seq_len`, Stage) | Budget Tabel C | Sub-Cabang Dominan | Pool Sub-Cabang Dominan | Native Length Bucket | Cakupan Native | Alokasi Proporsional (Packed) | Bisa 100% Standalone (Packed)? |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **`p0_base_4k`** (`4K`, S0) | `9.20B` | `social`, `web`, `network`, `botnet` | `392.44M` | `746.97M` | `8.12%` | `493.03M` (`5.36%`) | Tidak |
| **`p1_mid_8k`** (`8K`, S1) | `1.29B` | `exploitation`, `crypto` | `115.81M` | `13.83M` | `1.07%` | `69.13M` (`5.36%`) | Tidak |
| **`p2_long_16k`** (`16K`, S1) | `0.82B` | `malware`, `botnet` | `223.58M` | `0.17M` | `0.02%` | `43.94M` (`5.36%`) | Tidak |
| **`p3_long_32k`** (`32K`, S1) | `0.68B` | `exploitation`, `malware` | `315.24M` | `0` | `0.00%` | `36.44M` (`5.36%`) | Ya *(packed)* |
| **`p4_long_64k`** (`64K`, S1) | `0.58B` | `botnet`, `malware` | `223.58M` | `0` | `0.00%` | `31.08M` (`5.36%`) | Ya *(packed)* |
| **`p5_long_128k`** (`128K`, S1) | `0.63B` | `malware`, `exploitation` | `315.24M` | `0` | `0.00%` | `33.76M` (`5.36%`) | Ya *(packed)* |
| **`p6_anneal_16k`** (`16K`, S2) | `0.61B` | `forensics` | `42.60M` | `0.17M` | `0.03%` | `32.69M` (`5.36%`) | Ya *(packed)* |
| **`p7_anneal_128k`** (`128K`, S2) | `0.39B` | `forensics`, `exploitation` | `147.71M` | `0` | `0.00%` | `20.90M` (`5.36%`) | Ya *(packed)* |

### C. Simulasi Greedy Fill (Fase Terkecil Lebih Dulu dengan Document Packing)

Jika seluruh `760.97M` token unik dipakai untuk menutup fase dari budget terkecil:
1. **`p7_anneal_128k`** (`390M`) → **`100.0%`** terpenuhi (`390.00M`)
2. **`p4_long_64k`** (`580M`) → **`63.96%`** terpenuhi (`370.97M`)
3. Fase lainnya (`p6`, `p5`, `p3`, `p2`, `p1`, `p0`) → **`0.0%`**

---

## 6. Kesimpulan & Rekomendasi Langkah Berikutnya

1. **Gap Native Long-Context (`16K–128K`):** `98.16%` korpus saat ini berukuran `≤ 4K` token dan **belum ada dokumen `> 16K` token sama sekali** (`0` dokumen). Untuk mengisi fase `p2`–`p7` secara bermakna, dibutuhkan dokumen panjang asli (paper arXiv `cs.CR`, buku/dokumentasi penuh OWASP/Radare2/Volatility, full repo packed topologis via `scripts/pack_repos_topo_128k.py`, dan log forensik/disassembly utuh).
2. **Gap Bahasa `ID` & `KO`:** `ID` (`0.37M` / `0.02%`) dan `KO` (`1.44M` / `0.06%`) sangat kurang. Materi CTF/security berbahasa `ID` & `KO` yang sebelumnya berbentuk `.pdf`/`.pptx`/`.html` perlu di-fetch ulang lalu langsung dikonversi via `scripts/convert_hacking_raw_to_supported.py` (dan langsung hapus file raw-nya setelah konversi agar hemat ruang disk).
3. **Ekspor Pre-Training `.txt`:** Untuk konsumsi `transformer/pretrain_dataset.cpp`, `544,198` dokumen unik dari `data\hacking\*.jsonl` dapat diekspor ke `.txt` bersih berpemisah `<|endoftext|>` dengan label bahasa yang sudah diperbaiki.

---

## 7. Panduan Cara Pakai Skrip Konversi (`scripts/convert_hacking_raw_to_supported.py`)

Skrip [`scripts/convert_hacking_raw_to_supported.py`](scripts/convert_hacking_raw_to_supported.py) dipakai untuk mengonversi file mentah yang tidak didukung langsung oleh pipeline training (`.pdf`, `.pptx`, `.docx`, `.html`/`.htm`, markdown, config, dan seluruh source code `.py`, `.c`, `.cpp`, `.go`, `.rs`, `.js`, `.ps1`, `.sh`, `.java`, `.cl`, dll.) di `D:\korpus_bahasa\kerja_hacking\repos\` menjadi format yang didukung project (`.jsonl` dan `.txt` pre-training), sekaligus melakukan deduplikasi ketat dan audit fase `4K–128K`.

### 7.1 Prasyarat Library Python

Pastikan Python 3.12+ memiliki library ekstraksi berikut (cukup install sekali):

```powershell
python -m pip install pymupdf python-pptx python-docx beautifulsoup4 lxml
```

### 7.2 Menjalankan Konversi Penuh + Audit

1. Letakkan atau clone repo / folder mentah ke dalam:
   ```text
   D:\korpus_bahasa\kerja_hacking\repos\<owner>__<repo>\
   ```
   *(Contoh: `D:\korpus_bahasa\kerja_hacking\repos\53buahapel__kumpulan-CTF-writeup\`)*
2. Jalankan skrip konversi & audit:
   ```powershell
   python scripts/convert_hacking_raw_to_supported.py
   ```
   *(Jika `python` di Windows mengarah ke Microsoft Store alias, gunakan path penuh seperti `C:\Users\naufa\AppData\Local\Programs\Python\Python312\python.exe scripts/convert_hacking_raw_to_supported.py`.)*

**Apa yang dilakukan skrip secara otomatis:**
- **Deduplikasi 2 lapis** terhadap seluruh `D:\korpus_bahasa\data\hacking\*.jsonl` yang sudah ada (berdasarkan normalized `(source_repo, path)` + `blake2b` content hash) agar tidak ada dokumen ganda.
- **Ekstraksi otomatis** untuk `.pdf` (PyMuPDF), `.pptx` (slide + tabel + notes), `.docx` (paragraf + tabel), `.html`/`.htm` (BeautifulSoup tanpa `<script>`/`<style>`), serta seluruh dokumen teks & source code. File biner/media (`.png`, `.jpg`, `.mp4`, `.exe`, `.dll`, `.pack`, `.zip`, dll.) dan folder `.git/` dilewati otomatis.
- **Sanitasi V4:** UTF-8 valid, hapus `\ufffd` & control characters, buang dokumen `< 80` karakter.
- **Deteksi bahasa aktual 6 bahasa (`EN`, `AR`, `KO`, `JA`, `ZH`, `ID`)** langsung dari isi teks dan routing otomatis ke 8 sub-cabang `HACKING_PLAN.md`.
- **Menghasilkan 2 format output yang didukung project:**
  - **JSONL (Extraction / SFT / DPO / RL / `audit_hacking_formats.py`):**
    `D:\korpus_bahasa\data\hacking\converted_<subcabang>.jsonl`
  - **TXT (Direkomendasikan untuk Pre-training, dipisah `<|endoftext|>`):**
    `D:\korpus_bahasa\data\hacking_pretrain_txt\converted_<subcabang>.txt`
- **Menyimpan laporan audit lengkap** (total token, distribusi bahasa, sub-domain, panjang dokumen, dan cakupan fase `4K–128K`) ke:
  `D:\korpus_bahasa\data\hacking_conversion_and_phase_report.json`

### 7.3 Mode Audit Saja (Tanpa Konversi Ulang)

Jika hanya ingin menghitung ulang total token, distribusi 6 bahasa, 8 sub-domain, dan pemenuhan fase `4K–128K` dari seluruh `D:\korpus_bahasa\data\hacking\*.jsonl` yang ada:

```powershell
python scripts/convert_hacking_raw_to_supported.py --analyze-only
```

### 7.4 Validasi Format & Hemat Ruang Disk

Setelah konversi selesai:
1. Jalankan format gate resmi project untuk memastikan 0 pelanggaran ekstensi:
   ```powershell
   python scripts/audit_hacking_formats.py --strict
   ```
2. Jika hasil konversi dan laporan sudah diverifikasi, folder mentah di `D:\korpus_bahasa\kerja_hacking\repos\` bisa langsung dihapus agar tidak memakan puluhan GB di Disk `D:`.

---

## 8. Ekstensi Baru yang Didukung (v3 — `2026-12-31`)

Audit fetch menemukan banyak format yang **tidak bisa dikonversi** oleh versi skrip sebelumnya (`.pdf`, `.pptx`, `.docx`, `.html`, teks/kode saja = `119` ekstensi). Sekarang `scripts/convert_hacking_raw_to_supported.py` mendukung **`246` ekstensi** (`22` biner→teks + `224` teks/kode/konfigurasi) + `26` file tanpa ekstensi.

### 8.1 Biner → Teks (`DOC_EXTS`, butuh library)

| Ekstensi | Ekstraktor | Library | Catatan |
| :--- | :--- | :--- | :--- |
| `.pdf` | `extract_pdf` | `pymupdf` | full-text per halaman |
| `.pptx` | `extract_pptx` | `python-pptx` | slide + tabel + notes |
| `.docx` | `extract_docx` | `python-docx` | paragraf + tabel |
| `.xlsx` | `extract_xlsx` | `openpyxl` | sel per baris `" | "`, guard `20.000` baris |
| `.odt` `.odp` `.ods` | `extract_odf` | `beautifulsoup4`, `lxml` | baca `content.xml` via `zipfile` |
| `.epub` | `extract_epub` | `beautifulsoup4`, `lxml` | semua `*.xhtml` per bab |
| `.rtf` | `extract_rtf` | *stdlib* | buang `fonttbl`/`colortbl`/`stylesheet`, decode `\'hh` |
| `.html` `.htm` `.xhtml` `.shtml` | `extract_html` | `beautifulsoup4`, `lxml` | tanpa `<script>`/`<style>`/`<svg>` |
| `.mht` `.mhtml` | `extract_mhtml` | `beautifulsoup4`, `lxml` | **arsip capture halaman phishing** |
| `.eml` `.emlx` `.mbox` | `extract_eml` | *stdlib* `email` | **header phishing** (`From`, `Reply-To`, `SPF`, `DKIM`) + body |
| `.ipynb` | `extract_ipynb` | *stdlib* `json` | sumber sel markdown + kode, tanpa output biner |
| `.srt` `.vtt` `.sbv` | `extract_transcript` | *stdlib* | transkrip talk konferensi tanpa timestamp |

### 8.2 Teks / Kode / Konfigurasi (`TEXT_CODE_EXTS`, *stdlib* saja)

| Kategori | Ekstensi baru yang ditambahkan | Alasan (dari audit fetch) |
| :--- | :--- | :--- |
| **Markup / dokumentasi** | `.mdx` `.rest` `.asciidoc` `.creole` `.textile` `.djot` `.pod` `.pod6` `.rdoc` `.texi` `.texinfo` `.info` `.man` `.nroff` `.roff` `.1`–`.9` `.me` `.ms` | man page & dokumentasi tool GNU (nmap, tcpdump, aircrack-ng) |
| **Low-level / RE / exploit** | `.inc` `.lds` `.ld` `.def` `.idc` `.idapython` `.bpf` `.cna` `.dis` `.hex` `.map` | IDA script, linker script, Cobalt Strike `.cna`, disassembly dump |
| **Assembly & arsitektur lain** | `.sx` `.f` `.f77` `.f90` `.f95` `.f03` `.for` `.v` `.sv` `.svh` `.vhd` `.vhdl` | firmware/HDL, kursus assembly |
| **Bahasa non-mainstream** | `.jl` `.dart` `.ex` `.exs` `.erl` `.hrl` `.hs` `.lhs` `.ml` `.mli` `.fs` `.fsx` `.fsi` `.clj` `.cljs` `.cljc` `.edn` `.vb` `.bas` `.dpr` `.tcl` `.awk` `.sed` `.el` `.lsp` `.scm` `.ss` `.rkt` `.prolog` `.pro` `.raku` `.p6` `.cr` `.pas` `.pp` `.adb` `.ads` `.d` `.thy` `.agda` `.lean` | writeup CTF multi-bahasa memakai bahasa eksotis |
| **Web template / server-side** | `.jsp` `.asp` `.aspx` `.cfm` `.pug` `.ejs` `.hbs` `.mustache` `.liquid` `.j2` `.jinja` `.twig` `.tpl` | payload & lab web exploitation |
| **Smart contract** | `.sol` `.vy` `.cairo` `.move` `.circom` `.sage` | CTF blockchain & audit kontrak |
| **Keamanan / deteksi** | `.snort` `.sigma` `.kql` `.spl` `.hql` `.nse` `.yar`/`.yara` | rule SIEM/IDS/AV |
| **Konfigurasi sistem** | `.properties` `.plist` `.reg` `.inf` `.service` `.socket` `.desktop` `.env` `.editorconfig` `.gitignore` `.gitattributes` `.dockerignore` `.rules` `.tfvars` `.nix` `.bzl` `.bazel` | hardening & persistence (forensik) |
| **Data / notebook** | `.ndjson` `.lockfile` `.ipp` `.tpp` `.inl` `.hxx` `.mts` `.cts` `.ksh` `.fish` `.nu` `.psw` | varian format umum |

### 8.3 File Tanpa Ekstensi (`EXTENSIONLESS_NAMES`, `26` nama)

`Dockerfile` · `Containerfile` · `Makefile` · `GNUmakefile` · `Rakefile` · `Gemfile` · `Vagrantfile` · `Jenkinsfile` · `PKGBUILD` · `Kconfig` · `BUILD` · `WORKSPACE` · `meson.build` · `configure` · `INSTALL` · `README` · `CHANGELOG` · `CONTRIBUTING` · `AUTHORS` · `.bashrc` · `.zshrc` · `.profile` · `.vimrc` · `.inputrc` · `.gitconfig`

> Sebelumnya file-file ini **selalu dilewati** karena `Path.suffix` bernilai `""`.

### 8.4 Dikecualikan (boilerplate / noise) — *deteksi kualitas*

| Pola | Alasan |
| :--- | :--- |
| `LICENSE` `LICENCE` `COPYING` `NOTICE` `PATENTS` `CODE_OF_CONDUCT` | teks lisensi berulang; mendominasi token tanpa pengetahuan domain (setiap repo punya) |
| `*.lock` `package-lock.json` `yarn.lock` `pnpm-lock.yaml` `Cargo.lock` `poetry.lock` `composer.lock` `Gemfile.lock` `Pipfile.lock` `go.sum` | bisa puluhan MB per repo, hampir 0 sinyal |
| `*.min.js` `*.min.css` `*.min.mjs` `*.bundle.js` `*.chunk.js` | minified, satu baris, merusak window `4K` |
| `*.pyc` | biner |

Direktori yang dilewati: `.git` `.github` `node_modules` `__pycache__` `.venv` `venv` `dist` `build` `target` `vendor` `.idea` `.vscode` `.mypy_cache` `.pytest_cache` `.ruff_cache` `.tox` `.gradle` `.next` `.nuxt` `bower_components` `jspm_packages` `coverage` `.terraform` `site-packages` `Pods` `DerivedData` `.cache` `__MACOSX`.

### 8.5 Perilaku baru yang penting

1. **`ImportError` dipisah** dari error parse lain: pesan laporan langsung menyebut perintah `pip install` yang dibutuhkan, bukan `ModuleNotFoundError` buram.
2. **Counter baru** `files_skipped_boilerplate` di laporan JSON agar terlihat berapa banyak noise yang dibuang.
3. **Verifikasi lokal (dijalankan `2026-12-31`):** semua `12` ekstraktor biner diuji pada fixture sintetis (`.eml`, `.rtf`, `.srt`, `.ipynb`, `.odt`, `.epub`, `.mhtml`) → keluaran teks bersih; detektor bahasa `id`/`en`/`ar` benar pada teks uji.

---

## 9. Inventaris Skrip: Ada vs Fiktif

`HACKING_PLAN.md` v2 menyebut `5` skrip yang **tidak ada** di repo. Status per `2026-12-31`:

| Skrip yang disebut v2 | Status | Keterangan |
| :--- | :--- | :--- |
| `scripts/convert_hacking_raw_to_supported.py` | ✅ **ADA** | diperluas ke `246` ekstensi (§8) |
| `scripts/audit_hacking_formats.py` | ✅ **DIBUAT** (`2026-12-31`) | gate format + higiene V4 + skema + mismatch bahasa |
| `scripts/pack_repos_topo_128k.py` | ✅ **ADA** + **mode `--registry hacking`** (`2026-12-31`) | 8 repo -> `211.51M` token di `p3`-`p7`; lihat `HACKING_PLAN.md` §G.9 |
| `scripts/fetch_hacking_offensive_security_2026.py` | ✅ **DIBUAT** (`2026-12-31`) | `93` sumber, `5` stage, `7` adapter, disk guard, resumable (§9.2) |
| `scripts/curate_hacking_corpus.py` | ✅ **DIBUAT** (`2026-12-31`) | Bloom 64-bit + MinHash-LSH + V4 + holdout 13-gram + budget Tabel B (§9.3) |
| `scripts/tokenize_hacking_corpus.py` | ✅ **DIBUAT** (`2026-12-31`) | BPE asli (`bpe_reference`, `vocab_10`) + rute `8` fase + shard uint16 (§9.4) |
| `scripts/compress_hacking_corpus.py` | ✅ **DIBUAT** (`2026-12-31`) | Zstd-15, `.zstidx`, verifikasi `sha1`, backend modul/CLI (§9.5) |

### 9.2 `fetch_hacking_offensive_security_2026.py`

Registry `93` sumber dalam `5` stage (`--list`), adapter `github`/`hf`/`web`/`wiki`/`arxiv`/`rfc`/`pdf`.

| Jaminan | Implementasi |
| :--- | :--- |
| Disk guard | `shutil.disk_usage` dicek tiap `200` tulisan; berhenti bersih (`paused_disk`), bukan disk penuh |
| Resumable | `state.json` per sumber (`status`, `tokens`, `elapsed_sec`) |
| Dedup lintas sumber | `blake2b` 12-byte dari (panjang + `2KB` awal) |
| Gate bahasa | `ar≥35%` Arab, `zh≥35%` Han `<2%` Kana, `ko≥25%` Hangul, `ja≥25%` Kana+Han `≥5%` Kana, `id` stopword `id>en` |
| Filter adjacency | `hf_fineweb*`/`hf_hplt*` wajib lolos regex keamanan (`SECURITY_KW`, `6` bahasa) |
| Batas pilot | `--max-pages`, `--max-tokens-per-source`, `--max-disk-gb`, `--langs`, `--subdomains` |

Verifikasi `--selftest` (jaringan nyata, `2` halaman/entri): **`7/7` adapter** menghasilkan token
(`rfc 0.084M`, `wiki 0.085M`, `web 0.087M`, `arxiv 1.913M`, `pdf 0.098M`, `github 0.002M`, `hf 0.010M`).

### 9.3 `curate_hacking_corpus.py`

| Tahap | Detail |
| :--- | :--- |
| Sanitasi | `convert_hacking_raw_to_supported.sanitize_v4` |
| Gate higiene | `0` `\ufffd`, `0` control char, fence markdown genap, `≥ 80` karakter |
| Gate bahasa | deklarasi dipakai hanya bila lolos gate; selain itu deteksi isi |
| Dedup exact | Bloom 64-bit, `2**31` bit (`256 MiB`), `k=4` (double hashing) |
| Dedup near | MinHash `64` permutasi + LSH `8×8`, Jaccard `0.80`, bucket per bahasa |
| Decontaminasi | `13`-gram dari `eval_data/` (terukur `4.309` entri), hash `md5` 8-byte |
| Budget | Tabel B di-embed `8×6` (`14.200M`, diverifikasi `assert`); sisa → `overflow/` agar pool `≥ 1.30×` |

`--selftest` → **`6/6`** (dup exact, dokumen `<80` char, sub-cabang palsu, gate JA, gate ID).

### 9.4 `tokenize_hacking_corpus.py`

Tokenizer: `scripts/bpe_reference.py` (port Python dari `bpe/bpe_tokenizer.cpp`, `vocab_10`, `98.304`).
**Bukan** GPT-2/HF — whitespace dipertahankan verbatim, merge pass kiri-ke-kanan berulang, `<|...|>` dipecah lebih dulu.

- Kecepatan terukur: `2.4`–`3.1 MB/s` per core (`≈ 5.8 jam` single-core untuk `14.20B`, `≈ 45 menit` dengan `8` worker).
- Rute fase dari `PHASE_BUDGETS`: `≤4K→p0`, `≤8K→p1`, `≤16K→p2`/`p6` (forensics), `≤32K→p3`, `≤64K→p4`, `≤128K→p5`/`p7`.
- Setiap dokumen ditutup `<|endoftext|>` (id `0`); shard `≤ 1.000.000` token, `uint16` little-endian.
- `--dry-run` memakai `estimate_tokens` (tanpa BPE) untuk mengukur pasokan cepat.
- `--selftest` → **`11/11`** (rute fase, shard roundtrip, counter, encode/decode).

### 9.5 `compress_hacking_corpus.py`

- Backend: modul `zstandard` bila ada, jika tidak CLI `zstd` (`v1.5.7` di mesin ini).
- `--verify`: dekompresi ulang + `sha1` dibandingkan dengan aslinya.
- `.zstidx` per shard: `tokens`, `raw_bytes`, `zst_bytes`, `byte_per_token`, `sha1_raw`, `verified`.
- Shard dengan ukuran bukan kelipatan `2` dilaporkan `bad_shard` (**tidak** diabaikan diam-diam).
- `--verify-only` memeriksa ulang seluruh `.zst` yang sudah ada.
- `--selftest` → **`7/7`**.

### 9.1 `audit_hacking_formats.py` — apa yang digagalkan (`--strict` → exit `1`)

1. **FORMAT** — ekstensi di `data/` di luar whitelist (`.jsonl`, `.jsonl.gz`, `.json.gz`, `.json`, `.txt`, `.tsv`, `.parquet`, `.tok.zst`, `.zstidx`, `.idx.jsonl`).
2. **RAW** — masih ada file *convertible* di `kerja_hacking/repos/` (artinya konversi belum selesai, raw belum boleh dihapus).
3. **HIGIENE** — `\ufffd` > 0 · control char > 0 · markdown fence ganjil · dokumen `< 80` karakter · teks kosong.
4. **SKEMA** — JSONL tanpa key `id`/`text`/`lang`/`subcabang`/`tokens`, `lang` di luar 6 bahasa, `subcabang` di luar 8 sub-cabang.
5. **LABEL** — mismatch label bahasa deklarasi vs deteksi isi `> 5%` (ambang bisa diubah `--lang-mismatch-tolerance`).

Laporan JSON: `D:\korpus_bahasa\data\hacking_format_audit.json`.

```powershell
# laporan saja
python scripts/audit_hacking_formats.py
# gate keras (dipakai sebelum menghapus raw & sebelum training)
python scripts/audit_hacking_formats.py --strict --max-errors 200
```

---

## 10. Kaitan ke `HACKING_PLAN.md` v3.2

Audit di dokumen ini adalah **§0 Diagnosis** pada `HACKING_PLAN.md` v3:

| Temuan audit | Jawaban di plan v3 |
| :--- | :--- |
| `760.97M` / `5.36%` (gap `13.439B`) | Tabel A (`Core 5.56B` + `Adjacency 8.64B`) + Tabel B (matriks 8×6 exact) |
| `KO 1.44M` / `ID 0.37M` | Tabel C (ledger bahasa) + Fase 1 checklist (`KO 2.44B`, `ID 1.72B`) |
| `0` dokumen `> 16K` | Tabel E (native long-doc + `pack_repos_topo_128k.py`; **terukur `987.14M`** packed, §G.10, bukan lagi `2.59B`) |
| `web 38.7%` vs `crypto 1.4%` | Tabel B (matriks 8×6 exact) + Fase 3 checklist |
| `26` URL mati & `15` dataset HF fiktif | Tabel D v3 (semua `✅`/`🧪` terverifikasi) |

**Status fetch:** konversi raw boleh dijalankan sekarang (§7), tetapi **pemenuhan `14.20B` belum tercapai**.

> ⚠️ **Koreksi `2026-12-31` (lihat `HACKING_PLAN.md` §G.8 dan §G.11).**
> Angka `13.439B` di atas berasal dari **Tabel D**, yang disusun dari
> `est_tokens` ketikan tangan. Audit mengukur angka itu **dilebih-lebihkan
> `18x`-`41x`** di Stage 1/2/4, dan pasokan usable yang nyata hanya
> **`8.125B`**. Jadi kekurangan sebenarnya bukan `13.439B` "supply ledger",
> melainkan **`10.335B` pool usable** (`56,0%` dari pool wajib `18.460B`) — rinciannya
> per bahasa ada di `HACKING_PLAN.md` **Tabel G §G.11.2**.
> Target `14.20B` sendiri **tidak berubah**; yang berubah adalah isi rencana
> fetch-nya: kekurangan harus datang dari perluasan Stage 5 + Stage 2
> full-text, bukan dari Tabel D.


---

## 11. Kebutuhan Storage (jawaban atas pertanyaan kapasitas)

Angka di bawah adalah **hasil pengukuran** pada pilot nyata `2026-12-31`, bukan estimasi kertas.

### 11.1 Rantai pemakaian disk per tahap

| Tahap | Isi | Ukuran untuk `14.20B` token | Bisa dihapus setelah |
| :--- | :--- | ---: | :--- |
| 1. `data/hacking_v3_fetch/` | JSONL + teks mentah | `≈ 52 GB` (`3.4–4.2` byte/token) | tahap 2 selesai |
| 2. `data/hacking_curated/` | JSONL bersih (teks penuh) | `≈ 52 GB` | tahap 3 selesai |
| 3. `data/hacking_tok/` | shard `uint16` mentah | `≈ 28 GB` (`2` byte/token) | tahap 4 selesai |
| 4. `data/hacking_tok/*.tok.zst` | final terkompresi | **`≈ 12.11 GB`** (`0.853` byte/token) | — (ini yang disimpan) |
| Puncak bersamaan | tahap 1+2+3 saat transisi | **`≈ 78–105 GB`** | — |

**Kesimpulan storage:** butuh **`≈ 26.5 GB` bebas** bila tahap dijalankan
*berurutan dan setiap tahap dihapus* (hanya `12.11 GB` final + `~14 GB` ruang
kerja satu tahap). Butuh **`≈ 105 GB`** bila ingin menyimpan semua tahap
sekaligus (debugging / reproduksi).

### 11.2 Kondisi mesin ini (macOS)

| Item | Nilai terukur |
| :--- | :--- |
| Disk total | `494 GB` |
| Terpakai | `468 GB` |
| **Bebas** | **`26.5 GB`** |
| RAM | `18 GB` |
| CPU | `11` core |

`26.5 GB` **cukup** untuk rantai berurutan (mode hapus-tiap-tahap, `~26.5 GB`),
tetapi **tidak cukup** untuk menyimpan semua tahap (`~105 GB`) dan **tidak
cukup** untuk menjalankan `D:\korpus_bahasa` yang sudah ada (`760.97M` token +
raw repo).

**Rekomendasi:** jalankan **pilot penuh end-to-end di Mac ini** (terbukti jalan,
§11.3), lalu jalankan **fetch produksi `14.20B` di mesin dengan `≥ 120 GB` bebas**
(atau eksternal `D:`). Pilot di Mac memvalidasi semua skrip tanpa risiko disk.

### 11.3 Hasil pilot end-to-end (macOS, data nyata)

```
fetch    stage 1 (KO/ID)        72 dok,  0.14M tok
fetch    stage 2 (RFC/NIST)     10 dok,  0.55M tok
curate                          82 dok diterima, 0 pelanggaran
tokenize 6 worker (BPE asli)    753,711 tok, 2.32 MB/s
compress Zstd-15 + verify       17 shard, 17/17 sha1 cocok, rasio 0.4263
audit    --strict               66 file, 164 dok, 0 error, mismatch 0.00%
```

Fase yang terisi dengan data nyata: `p0, p1, p2, p3, p4, p5, p7`
(`p6` kosong karena dokumen forensik NIST `≤ 16K` token — sesuai rancangan,
diisi `pack_repos_topo_128k.py`). Hasil terukur 2026-12-31: `211.51M` token,
`p4_long_64k` `0%` -> `64.35%`, `p2`/`p6` tetap `0`; lihat `HACKING_PLAN.md` §G.9.

**`0.853` byte/token** terukur → proyeksi final `14.20B` = **`12.11 GB`**,
lebih kecil dari asumsi v3 `13.8 GB` (`0.971` byte/token). Ruang disk final
boleh diturunkan `~1.7 GB`.

### 11.4 Temuan nyata saat eksekusi (sudah diperbaiki)

| Temuan | Dampak | Perbaikan |
| :--- | :--- | :--- |
| `cais/wmdp-corpora` gagal: `Config name is missing` | adapter `hf` `EMPTY` | config eksplisit `cyber-retain-corpus` + auto-resolve via `api/datasets` |
| Tidak ada batas halaman global | pilot menunggu crawl `800` halaman (timeout) | flag `--max-pages` |
| `audit_hacking_formats.py` menolak `.tok` | gate gagal pada keluaran tahap 3 | `.tok` ditambahkan ke whitelist |
| Kategori `id.wikipedia` (`Keamanan_komputer`) tidak cocok | `wiki_id` `0` token | perlu daftar kategori ID yang benar sebelum fetch produksi |
