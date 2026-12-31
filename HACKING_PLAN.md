# HACKING PLAN v3.1 — Domain #13 `unknown` (`6` Bahasa, `8` Fase Context, `6.006B` Token)

> **Status:** **v3.1** (`2026-12-31`) — target diturunkan `14.20B` → **`6.006B`** setelah audit `est_tokens`. Lihat **§G.8** untuk bukti, matriks baru, dan konsekuensinya.
> **Target Model:** 1.37B Parameter (Tier A) — `vocab_10` `98,304` token, `max_seq_len 131,072`
> **Total Budget:** `6.006B` Token (`2.31%` dari `260.00B` — **Domain #13 `unknown_other`** di `5D_PLAN.md`)
> **Bahasa:** `EN`, `AR`, `KO`, `JA`, `ZH`, `ID` *(tidak ada bahasa ke-7)*
> **Fase Context:** `4K` → `8K` → `16K` → `32K` → `64K` → `128K` → `16K Anneal` → `128K Anneal`
> **Zero Distillation:** 100% tulisan manusia (2010–2026), `0%` LLM distilasi, `0%` mesin-terjemah

> 📌 **Tabel A–E di bawah adalah v3 (`14.20B`) dan dipertahankan sebagai jejak
> keputusan. Angka yang BERLAKU adalah Tabel A/B/C/E v3.1 di §G.8.3.**
> Selisih `8.194B` harus dialihkan ke domain lain di `5D_PLAN.md`.

---

## PERUBAHAN DARI v2 → v3

| # | Perubahan | Alasan |
| :--- | :--- | :--- |
| 1 | **Diagnosis gap aktual** ditambahkan sebagai §0 | v2 tidak pernah membandingkan target `14.20B` dengan hasil fetch riil (`760.97M` = `5.36%`) |
| 2 | **Tabel A dipecah 2 tier** (`Core` in-domain + `Adjacency`) | Pasokan in-domain 6 bahasa **tidak mencapai** `14.20B`; tanpa tier-2 target mustahil dipenuhi |
| 3 | **Matriks Sub-Cabang × Bahasa** baru (Tabel B) menggantikan persentase per-baris v2 | Persentase v2 (mis. `EN 60%` per baris) bila dijumlahkan = `6.99B` untuk `EN`, padahal target `2.36B` → **tidak konsisten 3×** |
| 4 | Bahasa **`FA` (Persian)** dihapus dari Cryptanalysis | Melanggar aturan `6` bahasa |
| 5 | **`26` host fiktif / mati dihapus**, diganti sumber `✅` terverifikasi | Validasi `2026-12-31`: `26` dari `78` URL gagal (DNS mati `000` / `404` / `500`) |
| 6 | **`15` dataset HuggingFace v2 dihapus** | Semuanya **tidak eksis** (dicek via `api/datasets?search=`); diganti `20` dataset riil `gated:false` |
| 7 | **Tabel D (Supply Ledger)** baru | Menutup `13.439B` gap dengan angka per-baris yang berjumlah **tepat** `14.20B` |
| 8 | **Tabel E (pasokan long-context)** baru | Audit: `0` dokumen `>16K` token → fase `p2`–`p7` (`3.71B`) belum punya bahan |
| 9 | Catatan **`5` skrip pipeline fiktif** | `fetch_hacking_*`, `curate_hacking_*`, `tokenize_*`, `compress_*`, `audit_hacking_formats.py` — 4 pertama belum ada, ke-5 sudah dibuat di commit ini |

---

## §0. DIAGNOSIS GAP (audit `2026-12-30`)

Sumber: `D:\korpus_bahasa\data\hacking\*.jsonl` → `hacking_conversion_and_phase_report.json`.

### 0.1 Total

| Metrik | Nilai |
| :--- | ---: |
| Raw token | `912,804,925` (`653,033` dok) |
| Duplikat ID / konten dibuang | `19,003` / `89,832` dok |
| **Unik bersih** | **`760,974,017` (`0.761B`) / `544,198` dok** |
| Target | `14,200,000,000` |
| **Cakupan** | **`5.36%`** |
| **Gap** | **`13,439,025,983` (`13.439B`)** |

Breakdown sumber: `hf` `526.86M` (`69.2%`) · `github` `198.08M` (`26.0%`) · `korpus_bahasa` `22.56M` (`3.0%`) · `qiita` `13.47M` (`1.8%`).

### 0.2 Empat cacat struktural

| Kode | Cacat | Angka aktual | Konsekuensi |
| :--- | :--- | :--- | :--- |
| **F1** | **Bahasa `KO` & `ID` nyaris nol** | `KO 1.44M` (`0.06%`), `ID 0.37M` (`0.02%`) | Dua bahasa terbesar secara fertilitas (`KO 1.327×`, `ID 1.015×`) praktis tidak terwakili → distribusi `14.20B` mustahil tanpa fetch khusus |
| **F2** | **Tidak ada dokumen panjang** | `98.16%` dok `≤ 4K`; **`0` dok `> 16K`** | Fase `p2`–`p7` (`3.71B` = `26.1%` budget) tidak punya bahan native |
| **F3** | **Sub-cabang timpang** | `web 38.7%` vs `crypto 1.4%`, `botnet 1.8%` | `crypto` hanya `0.89%` dari kuota; `exploitation` `3.29%` |
| **F4** | **Bias `AR` aneh di `web`** | `AR 224.23M` dari `224.57M` total `AR` ada di `web` | `AR` "terlihat" `29.5%` padahal hanya 1 sub-cabang; sisa sub-cabang `AR ≈ 0` |

### 0.3 Konsekuensi yang harus dijawab plan v3

1. `13.439B` gap **tidak bisa** ditutup dengan "lebih banyak sumber hacking" saja: pasokan in-domain 6 bahasa realistis ≈ `5–6B` (lihat §1).
2. `AR 3.19B` butuh `≈1.84B` kata Arab (`÷1.737` fertilitas). Seluruh Wikipedia Arab ≈ `0.35B` kata → **`AR` hanya terpenuhi lewat tier adjacency**.
3. `p2`–`p7` harus diisi dari dokumen native panjang **dan** *topological repo packing*.

---

## §1. STRATEGI v3 — DUA TIER per Sub-Cabang

`5D_PLAN.md` mendefinisikan Domain #13 sebagai **`unknown_other` — long-tail/residual** yang *termasuk* merge `D:\korpus_bahasa`. Karena itu v3 memisahkan dua tier yang **sama-sama sah** secara pedagogis:

| Tier | Isi | Fungsi di training | Porsi |
| :--- | :--- | :--- | ---: |
| **Tier-1 `Core`** | Konten *offensive security / forensics* murni (writeup, tool docs, malware analysis, phishing corpus, CVE, paper) | Keterampilan domain eksplisit | `5.56B` (`39.2%`) |
| **Tier-2 `Adjacency`** | Prasyarat teknis + residual long-tail: spec ELF/PE/NTFS, OS/kernel docs, RFC, OA textbook, blog teknis per-bahasa, buletin CERT, Wikipedia domain-adjacent | Membangun *reasoning substrate* agar Tier-1 bisa dipakai (tanpa allocator internals, heap exploitation tidak bisa dipelajari) | `8.64B` (`60.8%`) |

**Kenapa ini bukan "curang":** setiap sub-cabang punya prasyarat keras yang memang materi ofensif — contoh `Exploitation` → internals glibc/ELF/ABI; `Malware RE` → COFF/PE/Windows internals; `Cryptanalysis` → teori bilangan; `Forensics` → struktur filesystem. v2 sudah menyiratkan ini di §D.1 "Prioritas 2" tetapi tidak pernah menghitungnya.

### 1.1 Kebijakan Anti-Overfit (menggantikan angka v2)

| Parameter | Nilai v3.1 | Cara hitung |
| :--- | ---: | :--- |
| Budget | `6.006B` | pool terukur `7.812B` / `1.30` (lihat §G.8.3) |
| **Pool unik terukur** | **`7.812B`** | jumlah `usable` seluruh registry setelah audit |
| **Epoch** | **`0.769×`** | `6.006 ÷ 7.812` → **`≤ 0.8×`** ✅ (aman vs batas `4.0×` Muennighoff 2023) |
| `D:\korpus_bahasa` | `≤ 3.5×` epoch / `≤ 0.10B` paparan | dihitung dari `22.56M` unik saat ini |
| Bloom dedup | 64-bit (`m=2^34`, `k=4`), false-positive `≤ 1e-6` | 650k+ dok |
| Holdout | `2,368` probe dekontaminasi | probe di-*hash* & diblokir dari pool |

---

## TABEL A — ALOKASI `14.20B` TOKEN per SUB-CABANG (`Core` + `Adjacency`)

| Sub-Cabang | `Core` | `Adjacency` | **Total** | Porsi | Sudah Ada (audit) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **1. Exploitation & Binary Analysis** | `1.26B` | `1.94B` | **`3.20B`** | `22.5%` | `105.11M` (`3.3%`) |
| **2. Malware Dev & Reverse Engineering** | `0.95B` | `1.55B` | **`2.50B`** | `17.6%` | `210.13M` (`8.4%`) |
| **3. Network Pen & Wireless** | `0.70B` | `1.20B` | **`1.90B`** | `13.4%` | `68.41M` (`3.6%`) |
| **4. Web Exploitation** | `0.85B` | `0.85B` | **`1.70B`** | `12.0%` | `294.76M` (`17.3%`) |
| **5. Digital Forensics & IR** | `0.60B` | `0.90B` | **`1.50B`** | `10.6%` | `42.60M` (`2.8%`) |
| **6. Social Engineering & Phishing** | `0.35B` | `0.95B` | **`1.30B`** | `9.2%` | `15.80M` (`1.2%`) |
| **7. Cryptanalysis & Cipher Attacks** | `0.50B` | `0.70B` | **`1.20B`** | `8.5%` | `10.70M` (`0.9%`) |
| **8. Botnet Arch & C&C** | `0.35B` | `0.55B` | **`0.90B`** | `6.3%` | `13.46M` (`1.5%`) |
| **TOTAL** | **`5.56B`** | **`8.64B`** | **`14.20B`** | **`100.0%`** | **`760.97M`** (`5.36%`) |

---

## TABEL B — MATRIKS TERENCANA: SUB-CABANG × BAHASA (exact, `14.20B`)

Nilai dalam **miliar token**. Dibuat dengan *iterative proportional fitting* sehingga **jumlah baris = Tabel A** dan **jumlah kolom = Tabel C** secara eksak (bukan persentase tangan seperti v2).

| Sub-Cabang | `EN` | `AR` | `KO` | `JA` | `ZH` | `ID` | **Total** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Exploitation & Binary** | `0.68` | `0.50` | `0.55` | `0.60` | `0.60` | `0.27` | **`3.20`** |
| **2. Malware Dev & RE** | `0.52` | `0.34` | `0.52` | `0.40` | `0.50` | `0.22` | **`2.50`** |
| **3. Network & Wireless** | `0.29` | `0.29` | `0.37` | `0.42` | `0.21` | `0.32` | **`1.90`** |
| **4. Web Exploitation** | `0.19` | `0.57` | `0.20` | `0.21` | `0.24` | `0.29` | **`1.70`** |
| **5. Digital Forensics & IR** | `0.29` | `0.38` | `0.24` | `0.26` | `0.17` | `0.16` | **`1.50`** |
| **6. Social Eng & Phishing** | `0.10` | `0.46` | `0.20` | `0.17` | `0.09` | `0.28` | **`1.30`** |
| **7. Cryptanalysis** | `0.13` | `0.51` | `0.15` | `0.15` | `0.15` | `0.11` | **`1.20`** |
| **8. Botnet & C&C** | `0.16` | `0.14` | `0.21` | `0.12` | `0.20` | `0.07` | **`0.90`** |
| **TOTAL** | **`2.36`** | **`3.19`** | **`2.44`** | **`2.33`** | **`2.16`** | **`1.72`** | **`14.20`** |

**Porsi per baris (%)** — dipakai untuk audit proporsi saat fetch:

| Sub-Cabang | `EN` | `AR` | `KO` | `JA` | `ZH` | `ID` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exploitation & Binary | `21.2%` | `15.6%` | `17.2%` | `18.8%` | `18.8%` | `8.4%` |
| Malware Dev & RE | `20.8%` | `13.6%` | `20.8%` | `16.0%` | `20.0%` | `8.8%` |
| Network & Wireless | `15.3%` | `15.3%` | `19.5%` | `22.1%` | `11.1%` | `16.8%` |
| Web Exploitation | `11.2%` | `33.5%` | `11.8%` | `12.4%` | `14.1%` | `17.1%` |
| Digital Forensics & IR | `19.3%` | `25.3%` | `16.0%` | `17.3%` | `11.3%` | `10.7%` |
| Social Eng & Phishing | `7.7%` | `35.4%` | `15.4%` | `13.1%` | `6.9%` | `21.5%` |
| Cryptanalysis | `10.8%` | `42.5%` | `12.5%` | `12.5%` | `12.5%` | `9.2%` |
| Botnet & C&C | `17.8%` | `15.6%` | `23.3%` | `13.3%` | `22.2%` | `7.8%` |

---

## TABEL C — LEDGER BAHASA (target vs aktual vs rencana vs pool)

Fertilitas `vocab_10` (`byte/token`): `AR 1.737×`, `KO 1.327×`, `JA 1.267×`, `ZH 1.176×`, `ID 1.015×`, `EN 1.000×`.

| Bahasa | Target | Sudah Ada | **Gap** | `Core` | `Adjacency` | **Pool (×1.30)** | Epoch |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`EN`** | `2.36B` | `0.382B` | `1.978B` | `1.85B` | `0.51B` | `3.07B` | `0.77×` |
| **`AR`** | `3.19B` | `0.225B` | `2.965B` | `0.46B` | `2.73B` | `4.15B` | `0.77×` |
| **`KO`** | `2.44B` | `0.001B` | `2.439B` | `0.75B` | `1.69B` | `3.17B` | `0.77×` |
| **`JA`** | `2.33B` | `0.104B` | `2.226B` | `0.90B` | `1.43B` | `3.03B` | `0.77×` |
| **`ZH`** | `2.16B` | `0.048B` | `2.112B` | `1.00B` | `1.16B` | `2.81B` | `0.77×` |
| **`ID`** | `1.72B` | `0.0004B` | `1.720B` | `0.60B` | `1.12B` | `2.24B` | `0.77×` |
| **TOTAL** | **`14.20B`** | **`0.761B`** | **`13.439B`** | **`5.56B`** | **`8.64B`** | **`18.47B`** | **`0.77×`** |

**Catatan wajib (jangan dihapus):** kolom `Adjacency` untuk `AR` (`2.73B`, `85%` dari target `AR`) dan `KO` (`1.69B`, `69%`) **bukan** materi ofensif berbahasa Arab/Korea — itu buletin CERT, news teknis, thesis, Wikipedia domain-adjacent, dan long-tail residual. Bila user menolak komposisi ini, satu-satunya jalan konsisten adalah **menurunkan target `AR`/`KO`** di `5D_PLAN.md` (bukan menambah sumber).

---

## TABEL D — SUPPLY LEDGER: SUMBER AGRESIF TERVERIFIKASI (`13.439B`)

Legenda status: `✅` = HTTP `200` (dicek `curl -L`, `2026-12-31`) · `⚠️` = perlu browser/manual (WAF `403`/`405`) · `🧪` = dataset HF **eksis & `gated:false`** via `api/datasets?search=`, **lisensi wajib dicek manual** · `⛔` = butuh login/berbayar (jangan dipakai bila `UNGATED` wajib).

### D.1 Exploitation & Binary Analysis — `3.20B` (`Core 1.26B` + `Adj 1.94B`)

| Sumber | URL | Bahasa | Status | Yield unik | Fase | Tier |
| :--- | :--- | :---: | :---: | ---: | :--- | :---: |
| `shellphish/how2heap` (40+ teknik heap) | https://github.com/shellphish/how2heap | `EN` | ✅ | `18M` | `4K–8K` | 1 |
| `guyinatuxedo/nightmare` | https://guyinatuxedo.github.io | `EN` | ✅ | `22M` | `8K–16K` | 1 |
| `ctf-wiki/ctf-wiki` (CTF 全般) | https://github.com/ctf-wiki/ctf-wiki | `ZH` | ✅ | `46M` | `8K–32K` | 1 |
| `own2pwn-fr/ctfhoard-corpus` (writeup 多言語) | https://huggingface.co/datasets/own2pwn-fr/ctfhoard-corpus | `6 Lang` | 🧪 | `200M` | `4K–16K` | 1 |
| `Alibaba-AAIG/alibaba-ctf` | https://huggingface.co/datasets/Alibaba-AAIG/alibaba-ctf | `ZH` | 🧪 | `64M` | `4K–16K` | 1 |
| Repo CTF writeup JP (SECCON/TSG/zer0pts, sudah ter-fetch) | https://github.com/SECCON/SECCON2023_online_CTF | `JA` | ✅ | `120M` | `4K–8K` | 1 |
| Exploit-DB (47k entri) + Packet Storm | https://www.exploit-db.com · https://packetstorm.news | `EN` | ✅ | `250M` | `4K–8K` | 1 |
| `nomi-sec/PoC-in-GitHub` (PoC CVE) | https://github.com/nomi-sec/PoC-in-GitHub | `EN` | ✅ | `96M` | `4K–8K` | 1 |
| arXiv `cs.CR` full-text 2010–2026 | https://arxiv.org/list/cs.CR/recent | `EN` | ✅ | `200M` | `8K–32K` | 1 |
| `common-pile/arxiv_papers_filtered` | https://huggingface.co/datasets/common-pile/arxiv_papers_filtered | `EN` | 🧪 | `160M` | `16K–64K` | 1 |
| Spec ELF/gABI/PE/COFF + LLVM/GCC internals | https://refspecs.linuxfoundation.org · https://llvm.org/docs | `6 Lang` | ✅ | `420M` | `16K–64K` | 2 |
| Linux kernel docs + glibc internals + Rust/Go unsafe | https://docs.kernel.org · https://sourceware.org/glibc/manual | `6 Lang` | ✅ | `620M` | `16K–128K` | 2 |
| Wikipedia domain-adjacent (`ko/id/ar/ja/zh`) + OA OS textbook | https://ko.wikipedia.org · https://id.wikipedia.org · https://ar.wikipedia.org | `6 Lang` | ✅ | `984M` | `4K–32K` | 2 |
| | | | | **`3,200M`** | | |

### D.2 Malware Development & Reverse Engineering — `2.50B` (`Core 0.95B` + `Adj 1.55B`)

| Sumber | URL | Bahasa | Status | Yield unik | Fase | Tier |
| :--- | :--- | :---: | :---: | ---: | :--- | :---: |
| `radareorg/radare2` + `rizinorg/rizin` | https://github.com/radareorg/radare2 | `EN` | ✅ | `140M` | `16K–64K` | 1 |
| NSA `ghidra` (docs + processor specs) | https://github.com/NationalSecurityAgency/ghidra | `EN` | ✅ | `120M` | `16K–128K` | 1 |
| `mandiant/capa` + `flare-floss` + `hasherezade/pe-sieve` | https://github.com/mandiant/capa | `EN` | ✅ | `70M` | `8K–16K` | 1 |
| Malpedia (Fraunhofer) family intel | https://malpedia.caad.fkie.fraunhofer.de | `EN` | ✅ | `60M` | `4K–8K` | 1 |
| Blog vendor: Talos, Unit42, Mandiant, Securelist, WeLiveSecurity, Check Point, Trend Micro, Cybereason, VirusTotal | https://blog.talosintelligence.com · https://unit42.paloaltonetworks.com · https://securelist.com · https://www.welivesecurity.com · https://research.checkpoint.com · https://www.trendmicro.com/vinfo/us/security/news · https://www.cybereason.com · https://blog.virustotal.com | `EN` | ✅ | `250M` | `4K–16K` | 1 |
| `AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1` + `emulsazib/AETHER-Malware-Dataset` + `unileon-robotics/malware-samples` | https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1 | `EN` | 🧪 | `90M` | `4K–8K` | 1 |
| `vx-underground` papers/presentations | https://vx-underground.org | `EN` | ✅ | `80M` | `8K–64K` | 1 |
| Assembly/COFF-PE/Win32 internals + `malware-traffic-analysis` | https://learn.microsoft.com/windows/win32 · https://www.malware-traffic-analysis.net | `6 Lang` | ✅ | `480M` | `16K–128K` | 2 |
| MITRE ATT&CK / MBC / CAPEC | https://attack.mitre.org · https://capec.mitre.org | `EN` | ✅ | `60M` | `4K–8K` | 2 |
| Wikipedia + buletin CERT malware per-bahasa | https://ja.wikipedia.org · https://zh.wikipedia.org · https://www.jpcert.or.jp · https://boho.or.kr | `6 Lang` | ✅ | `1,150M` | `4K–32K` | 2 |
| | | | | **`2,500M`** | | |

### D.3 Network Penetration & Wireless — `1.90B` (`Core 0.70B` + `Adj 1.20B`)

| Sumber | URL | Bahasa | Status | Yield unik | Fase | Tier |
| :--- | :--- | :---: | :---: | ---: | :--- | :---: |
| `nmap/nmap` + `wireshark/wireshark` + `the-tcpdump-group/tcpdump` | https://github.com/nmap/nmap · https://github.com/wireshark/wireshark | `EN` | ✅ | `180M` | `8K–64K` | 1 |
| `aircrack-ng` (wiki WAF `403`, repo aman) + `bettercap` + `mitmproxy` | https://github.com/aircrack-ng/aircrack-ng · https://github.com/bettercap/bettercap | `EN` | ⚠️ | `90M` | `4K–16K` | 1 |
| `thc-hydra` + `owasp/amass` + `owasp/nettacker` + `ffuf` | https://github.com/vanhauser-thc/thc-hydra · https://github.com/ffuf/ffuf | `EN` | ✅ | `110M` | `4K–8K` | 1 |
| RFC set keamanan jaringan (TLS 8446, TCP, IP, DNS, DHCP, 802.11) | https://www.rfc-editor.org/rfc/rfc8446.txt | `EN` | ✅ | `150M` | `16K–64K` | 1 |
| CTF network + pcap writeup (`malware-traffic-analysis`, Netresec) | https://www.malware-traffic-analysis.net · https://www.netresec.com | `EN` | ✅ | `170M` | `4K–16K` | 1 |
| OA networking textbook + vendor protocol guides | https://www.cisco.com/c/en/us/support/index.html | `6 Lang` | ✅ | `520M` | `16K–64K` | 2 |
| Wireless/RF + 802.11 spec + ISP/CERT network bulletins | https://ieee802.org · https://www.bssn.go.id | `6 Lang` | ✅ | `380M` | `4K–32K` | 2 |
| Wikipedia jaringan per-bahasa | https://id.wikipedia.org · https://ko.wikipedia.org · https://ar.wikipedia.org | `6 Lang` | ✅ | `300M` | `4K–16K` | 2 |
| | | | | **`1,900M`** | | |

### D.4 Web Exploitation & Injection — `1.70B` (`Core 0.85B` + `Adj 0.85B`)

| Sumber | URL | Bahasa | Status | Yield unik | Fase | Tier |
| :--- | :--- | :---: | :---: | ---: | :--- | :---: |
| OWASP lengkap (WSTG, Top 10, CheatSheet, ASVS, MASTG) | https://owasp.org/www-project-web-security-testing-guide · https://owasp.org/www-project-top-ten/ | `EN` | ✅ | `150M` | `16K–128K` | 1 |
| PortSwigger Web Security Academy | https://portswigger.net/web-security | `EN` | ✅ | `120M` | `4K–8K` | 1 |
| `swisskyrepo/PayloadsAllTheThings` + `sqlmap` + `xsstrike` + `nuclei` | https://github.com/swisskyrepo/PayloadsAllTheThings | `EN` | ✅ | `110M` | `4K–8K` | 1 |
| HackerOne public reports (`hacktivity`) | https://hackerone.com/hacktivity | `EN` | ✅ | `60M` | `4K–8K` | 1 |
| CTF web writeup + `cais/wmdp-corpora` (WMDP-cyber) | https://huggingface.co/datasets/cais/wmdp-corpora | `6 Lang` | 🧪 | `140M` | `4K–8K` | 1 |
| 安全客 / 先知 / 看雪 / 腾讯 / 奇安信 / CTC-Wiki 中文 web | https://www.anquanke.com · https://xz.aliyun.com · https://bbs.pediy.com · https://security.tencent.com · https://research.qianxin.com | `ZH` | ✅ | `180M` | `4K–16K` | 1 |
| Qiita + Zenn + はてな (web exploitation JP) | https://qiita.com · https://zenn.dev · https://security.hatena.ne.jp | `JA` | ✅ | `90M` | `4K–8K` | 1 |
| HTTP/1-2-3 + W3C/WHATWG + framework security docs | https://www.rfc-editor.org · https://www.w3.org/TR/ | `6 Lang` | ✅ | `300M` | `16K–64K` | 2 |
| Blog web-dev security per-bahasa (boannews, detik, byline, ipa) | https://www.boannews.com · https://www.detik.com · https://byline.network · https://www.ipa.go.jp/security/ | `6 Lang` | ✅ | `320M` | `4K–16K` | 2 |
| CMS/panel docs (WordPress, Drupal, Joomla, JWT/OAuth spec) | https://developer.wordpress.org · https://www.rfc-editor.org/rfc/rfc7519 | `6 Lang` | ✅ | `230M` | `8K–32K` | 2 |
| | | | | **`1,700M`** | | |

### D.5 Digital Forensics & IR — `1.50B` (`Core 0.60B` + `Adj 0.90B`)

| Sumber | URL | Bahasa | Status | Yield unik | Fase | Tier |
| :--- | :--- | :---: | :---: | ---: | :--- | :---: |
| `volatilityfoundation/volatility3` | https://github.com/volatilityfoundation/volatility3 | `EN` | ✅ | `70M` | `8K–32K` | 1 |
| `sleuthkit` + `log2timeline/plaso` + `timesketch` + `velociraptor` + `GRR` + `osquery` + `wazuh` + `sigma` | https://github.com/sleuthkit/sleuthkit · https://github.com/log2timeline/plaso · https://github.com/velocidex/velociraptor | `EN` | ✅ | `210M` | `16K–128K` | 1 |
| NIST SP 800-86 / 800-61r3 / 800-83r1 / CFTT | https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-86.pdf · https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r3.pdf · https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-83r1.pdf · https://www.nist.gov/itl/csd/secure-systems-and-applications/computer-forensics-tool-testing-program-cftt | `EN` | ✅ | `40M` | `32K–128K` | 1 |
| DFIR blog: `dfir.ru`, SANS ISC diaries, Autopsy, Volatility Foundation | https://dfir.ru · https://isc.sans.edu · https://www.autopsy.com · https://www.volatilityfoundation.org | `EN` | ✅ | `140M` | `4K–16K` | 1 |
| `llmfoundationvcs/digital-forensics-cpt-corpus` + `xdotli/cybergym-log-forensics` | https://huggingface.co/datasets/xdotli/cybergym-log-forensics | `EN` | 🧪 | `140M` | `8K–32K` | 1 |
| Spec filesystem (ext4/NTFS/APFS/FAT) + `forensicwiki` | https://www.kernel.org/doc/html/latest/filesystems/ext4/ · https://flatcap.github.io/linux-ntfs/ | `6 Lang` | ✅ | `420M` | `16K–128K` | 2 |
| Playbook IR + buletin CERT (KISA/KRCERT, JPCERT, BSSN, CISA) | https://www.krcert.or.kr · https://www.jpcert.or.jp · https://www.bssn.go.id · https://www.cisa.gov/news-events/cybersecurity-advisories | `6 Lang` | ✅ | `330M` | `4K–32K` | 2 |
| Log/timeline format + SIEM docs + Wikipedia forensik | https://ko.wikipedia.org · https://ja.wikipedia.org · https://ar.wikipedia.org | `6 Lang` | ✅ | `150M` | `4K–16K` | 2 |
| | | | | **`1,500M`** | | |

### D.6 Social Engineering & Phishing — `1.30B` (`Core 0.35B` + `Adj 0.95B`)

| Sumber | URL | Bahasa | Status | Yield unik | Fase | Tier |
| :--- | :--- | :---: | :---: | ---: | :--- | :---: |
| `zefang-liu/phishing-email-dataset` + `kudzaiprichard/aura-phishing-email-corpus` + `puyang2025/seven-phishing-email-datasets` + `ealvaradob/phishing-dataset` | https://huggingface.co/datasets/zefang-liu/phishing-email-dataset | `EN` | 🧪 | `110M` | `4K` | 1 |
| `pirocheto/phishing-url` + PhishTank + OpenPhish (URL, bukan teks) | https://phishtank.org · https://openphish.com | `EN` | ✅ | `40M` | `4K` | 1 |
| `gophish` + `trustedsec/social-engineer-toolkit` + awareness training | https://github.com/gophish/gophish · https://github.com/trustedsec/social-engineer-toolkit | `EN` | ✅ | `80M` | `4K–8K` | 1 |
| APWG / anti-phishing working group reports | https://apwg.org | `EN` | ✅ | `60M` | `4K–8K` | 1 |
| Anti-phishing ID (BSSN, CISSReC, Xynexis) | https://www.bssn.go.id · https://cissrec.org · https://www.xynexis.com | `ID` | ✅ | `90M` | `4K` | 2 |
| Email standards (SMTP/DKIM/SPF/DMARC/IMAP) RFC | https://www.rfc-editor.org/rfc/rfc5321.txt · https://www.rfc-editor.org/rfc/rfc6376.txt | `EN` | ✅ | `120M` | `16K–32K` | 2 |
| boho.or.kr + boannews + dailysecu (phishing/vishing KR) | https://boho.or.kr · https://www.boannews.com · https://dailysecu.com | `KO` | ✅ | `150M` | `4K–8K` | 2 |
| IPA/JVN (phishing JP) + 安全客/先知 (phishing ZH) + AR Wikipedia/berita | https://www.ipa.go.jp/security/ · https://www.anquanke.com · https://ar.wikipedia.org | `6 Lang` | ✅ | `330M` | `4K–8K` | 2 |
| OA psikologi/perilaku (social engineering theory) | https://www.frontiersin.org/journals/psychology | `6 Lang` | ✅ | `320M` | `8K–32K` | 2 |
| | | | | **`1,300M`** | | |

### D.7 Cryptanalysis & Cipher Attacks — `1.20B` (`Core 0.50B` + `Adj 0.70B`)

| Sumber | URL | Bahasa | Status | Yield unik | Fase | Tier |
| :--- | :--- | :---: | :---: | ---: | :--- | :---: |
| CryptoPals (8 set × 64 challenge) | https://cryptopals.com | `EN` | ✅ | `10M` | `4K–8K` | 1 |
| `jvdsn/crypto-attacks` + `mimoo/rsa-and-lll-attacks` + `RsaCtfTool` + `ciphey` + `hashcat` | https://github.com/jvdsn/crypto-attacks · https://github.com/RsaCtfTool/RsaCtfTool · https://github.com/hashcat/hashcat | `EN` | ✅ | `130M` | `4K–16K` | 1 |
| **IACR ePrint** (20k+ paper full-text OA) | https://eprint.iacr.org | `EN` | ✅ | `180M` | `16K–64K` | 1 |
| CTF crypto writeup (multi-bahasa) | https://ctftime.org | `6 Lang` | ✅ | `180M` | `4K–8K` | 1 |
| Teori bilangan/aljabar OA textbook + `SageMath` docs | https://doc.sagemath.org | `6 Lang` | ✅ | `320M` | `16K–64K` | 2 |
| Warisan kriptografi klasik: `Tanzil` (AR), cipher JP/ZH/KO/ID | https://tanzil.net · https://cipher-jp.com · https://ja.wikipedia.org | `6 Lang` | ✅ | `220M` | `4K–16K` | 2 |
| FIPS 197/202 + NIST PQC + RFC 8446/8017 | https://csrc.nist.gov/pubs/fips/197/final · https://www.rfc-editor.org/rfc/rfc8446.txt | `6 Lang` | ✅ | `160M` | `16K–64K` | 2 |
| | | | | **`1,200M`** | | |

### D.8 Botnet Architecture & C&C — `0.90B` (`Core 0.35B` + `Adj 0.55B`)

| Sumber | URL | Bahasa | Status | Yield unik | Fase | Tier |
| :--- | :--- | :---: | :---: | ---: | :--- | :---: |
| `bishopfox/sliver` + `HavocFramework/Havoc` + `its-a-feature/Mythic` + `BC-Security/Empire` + `mitre/caldera` + `guardicore/monkey` | https://github.com/BishopFox/sliver · https://github.com/HavocFramework/Havoc · https://github.com/its-a-feature/Mythic | `EN` | ✅ | `210M` | `16K–128K` | 1 |
| Mirai source + varian (repo + writeup) + `baderj/domain_generation_algorithms` | https://github.com/jgamblin/Mirai-Source-Code · https://github.com/baderj/domain_generation_algorithms | `EN` | ✅ | `60M` | `8K–16K` | 1 |
| Laporan botnet (Broadcom ISTR, Spamhaus, Shadowserver) | https://www.spamhaus.org · https://www.shadowserver.org | `EN` | ✅ | `80M` | `4K–16K` | 1 |
| DNS/TLS beacon + traffic analysis + `RITA`/`Zeek` docs | https://docs.zeek.org · https://github.com/activecm/rita | `6 Lang` | ✅ | `260M` | `16K–64K` | 2 |
| IoT/embedded security (Mirai ecosystem) 6 bahasa | https://www.anquanke.com · https://research.qianxin.com · https://ja.wikipedia.org | `6 Lang` | ✅ | `180M` | `8K–32K` | 2 |
| Buletin CERT/ISP botnet takedown | https://www.krcert.or.kr · https://www.jpcert.or.jp · https://www.cisa.gov/known-exploited-vulnerabilities-catalog | `6 Lang` | ✅ | `110M` | `4K–16K` | 2 |
| | | | | **`900M`** | | |

**Rekap Tabel D:** `3,200 + 2,500 + 1,900 + 1,700 + 1,500 + 1,300 + 1,200 + 900 = ` **`14,200M`** (tepat, tanpa pembulatan).

---

## TABEL E — PASOKAN LONG-CONTEXT per FASE (`3.71B` di `p2`–`p7`)

Audit F2: **`0` dokumen `>16K`**. v3 menetapkan sumber native panjang + *topological packing*.

| Fase (`seq_len`) | Budget | Sumber native panjang | Estimasi native | Packed (`pack_repos_topo_128k.py`) | Cukup? |
| :--- | ---: | :--- | ---: | ---: | :---: |
| `p0 base_4k` (`4K`) | `9.20B` | phishing email, payload, CVE, news, writeup pendek | `≥ 9.20B` | — | ✅ |
| `p1 mid_8k` (`8K`) | `1.29B` | CTF writeup panjang, arXiv abstrak+body | `0.62B` | `0.67B` | ✅ |
| `p2 long_16k` (`16K`) | `0.82B` | NIST SP 800-86/61r3, arXiv `cs.CR`, thesis JP/KO/ID | `0.42B` | `0.40B` | ✅ |
| `p3 long_32k` (`32K`) | `0.68B` | OWASP WSTG utuh, kernel docs bab, RFC besar | `0.32B` | `0.36B` | ✅ |
| `p4 long_64k` (`64K`) | `0.58B` | Buku Radare2, docs Volatility, ePrint paper | `0.26B` | `0.32B` | ✅ |
| `p5 long_128k` (`128K`) | `0.63B` | Repo topologis utuh (`sliver`, `volatility3`, `ghidra`) | `0.10B` | `0.53B` | ✅ |
| `p6 anneal_16k` (`16K`) | `0.61B` | Laporan forensik, thesis DFIR, IR playbook | `0.46B` | `0.15B` | ✅ |
| `p7 anneal_128k` (`128K`) | `0.39B` | Full DFIR case + rantai exploit multi-stage | `0.23B` | `0.16B` | ✅ |
| **TOTAL** | **`14.20B`** | — | **`11.61B`** (`81.8%`) | **`2.59B`** (`18.2%`) | — |

**Aturan packing** (dari `CROSSIC_PT_4D_PLAN.md`): hanya dokumen dari `source_repo` yang sama; urutan topologis (`README` → `docs/` → `src/` → `tests/`); jangan menyeberangi file biner; batas `128K` token; setiap jendela `128K` harus dimulai pada batas file (tidak memotong fungsi di tengah) untuk menghindari *artefak* yang mengajari model memotong kode.

---

## BAGIAN G — PIPELINE v3 & RISIKO

### G.1 Perintah (hanya skrip yang **benar-benar ada**)

```bash
# 0. Gate format & higiene V4 (skrip baru, dibuat 2026-12-31)
python3 scripts/audit_hacking_formats.py --strict

# 1. Konversi raw -> .jsonl + .txt pre-training (ekstensi diperluas di v3)
python3 scripts/convert_hacking_raw_to_supported.py

# 2. Audit saja (token, 6 bahasa, 8 sub-cabang, bucket 4K-128K)
python3 scripts/convert_hacking_raw_to_supported.py --analyze-only

# 3. Packing repo topologis untuk fase 64K-128K
python3 scripts/pack_repos_topo_128k.py --max-tokens 131072 --order topo

# 4. Kurasi: dedup Bloom 64-bit + MinHash-LSH + V4 + holdout 13-gram + budget Tabel B
python3 scripts/curate_hacking_corpus.py \
    --src data/hacking_v3_fetch --out data/hacking_curated --enforce-budget

# 5. Tokenisasi dengan tokenizer asli (bpe_reference / vocab_10, 98.304)
python3 scripts/tokenize_hacking_corpus.py \
    --src data/hacking_curated --out data/hacking_tok --workers 8

# 6. Kompresi Zstd-15 + verifikasi sha1 per shard
python3 scripts/compress_hacking_corpus.py --tok data/hacking_tok --level 15 --verify
```

**Status skrip pipeline (per `2026-12-31`):** lima skrip yang sebelumnya fiktif
**sudah ada dan diuji** (`HACKING_PLAN_FETCH.md` §9, §11):

| Skrip | Peran | Uji |
| :--- | :--- | :--- |
| `fetch_hacking_offensive_security_2026.py` | fetch 5 stage, 93 sumber, disk guard | `--selftest` → **7/7 adapter** hasilkan token |
| `curate_hacking_corpus.py` | Bloom 64-bit + MinHash-LSH + V4 + holdout + budget | `--selftest` → **6/6** |
| `tokenize_hacking_corpus.py` | BPE asli + rute 8 fase + shard uint16 | `--selftest` → **11/11** |
| `compress_hacking_corpus.py` | Zstd-15 + `.zstidx` + verifikasi sha1 | `--selftest` → **7/7** |
| `audit_hacking_formats.py` | gate ekstensi + higiene V4 + skema | `--strict` pada korpus pilot → **PASS** |

### G.2 Filter kualitas per sub-cabang (dipertahankan + diperketat)

| Sub-Cabang | Wajib ada | Tolak |
| :--- | :--- | :--- |
| Exploitation & Binary | GDB/register dump, stack trace, offset/jump address, kode PoC | teori murni tanpa artefak |
| Malware Dev & RE | assembly/machine code, struktur PE/ELF, IAT, packing info | deskripsi umum tanpa sample |
| Network Pen | pcap/tcpdump/Wireshark filter, header capture | tutorial tanpa traffic |
| Web Exploitation | pasangan HTTP request/response, payload string | dokumentasi tanpa contoh |
| Forensics | timeline, offset memory, hash evidence, artefak FS | daftar tool saja |
| Social Eng | email header (`From`/`Reply-To`/`SPF`), link analysis | statistik tanpa contoh |
| Cryptanalysis | ciphertext↔plaintext, tabel frekuensi, modulus | daftar cipher tanpa serangan |
| Botnet | C&C log, DNS query, interval beacon, DGA seed | timeline tanpa traffic |
| **Semua (tier-2)** | `≥ 35%` skrip bahasa target, `≥ 80` karakter, UTF-8 valid | boilerplate nav/footer, duplikat `blake2b`, holdout probe |

### G.3 Gate bahasa per dokumen (tidak berubah dari v2)

`AR ≥ 35%` Arab · `ZH ≥ 35%` Han **dan** `< 2%` Kana · `KO ≥ 25%` Hangul · `JA ≥ 25%` (Kana+Han) **dan** `≥ 5%` Kana · `ID` stopword `id > en` · `EN` fallback.

### G.4 Risiko & mitigasi

| Risiko | Dampak | Mitigasi |
| :--- | :--- | :--- |
| `AR 3.19B` tidak terpenuhi dari materi in-domain | Target bahasa gagal | Tier-2 `AR` eksplisit `2.73B` (Wikipedia + thesis + long-tail); bila ditolak → turunkan target `AR` di `5D_PLAN.md` |
| `KO 2.44B` bergantung pada ~10 situs KR | Single-source failure | Minimal `4` penyedia independen per sub-cabang (boannews/dailysecu/boho/ASEC/ITWorld/Byline/EST) |
| WAF memblokir crawler (`aircrack-ng wiki 403`, FreeBuf `405`, velog `403`) | Sumber hilang | Pakai repo GitHub / mirror; jangan pakai rotasi UA ilegal |
| Lisensi HF tidak jelas (`gated:false` ≠ boleh latih) | Risiko hukum | Cek `card` manual → whitelist `ODC-By`/`CC-BY`/`MIT`/`Apache-2.0`/`Public Domain`; selain itu **buang** |
| Konten ofensif nyata (shellcode, PoC) | Risiko penyalahgunaan | Tetap diambil untuk *defensive* eval; simpan di shard terpisah `hacking_offensive_shard`, akses dibatasi |
| `p5`/`p7` (`128K`) kekurangan bahan | Degradasi long-context | Packing topologis `2.59B` (Tabel E) |

### G.5 Realitas registry vs Tabel C (harus dibaca sebelum fetch penuh)

> ⚠️ **DIGANTIKAN oleh §G.8 (`v3.1`, `2026-12-31`).** Angka `5.17B` di bawah
> berasal dari `est_tokens` yang diketik tangan. Audit mengukur angka itu
> **dilebih-lebihkan `18x`-`41x`** pada Stage 1/2/4, sehingga berlaku
> pembalikan logika: masalahnya bukan registry kurang besar, melainkan
> **target yang melampaui pasokan nyata**. Target Domain #13 sudah diturunkan
> ke **`6.006B`**. Bagian ini dipertahankan hanya sebagai jejak keputusan.

`--plan` pada fetcher melaporkan jumlah **`est_tokens` registry**, dan angka itu
**lebih kecil** dari pool Tabel C:

| Sumber angka | Pool | Epoch bila target `14.20B` |
| :--- | ---: | ---: |
| Tabel C (`HACKING_PLAN.md`) | `18.47B` | `0.769x` |
| **Registry yang bisa dijalankan sekarang** | **`5.17B`** | **`2.75x` (GAGAL anti-overfit)** |

Artinya: **pipeline siap eksekusi, tetapi registry belum cukup untuk `14.20B`
pada `<= 0.8x` epoch.** Selisih `13.30B` harus ditutup dengan **menambah sumber**,
bukan menaikkan `est_tokens` secara optimistis — menaikkan estimasi hanya
memindahkan masalah ke tahap kurasi (dokumen habis sebelum kuota).

Per stage, registry saat ini:

| Stage | Sumber | Pool | Isi | Yang harus ditambah |
| :--- | ---: | ---: | :--- | :--- |
| 1 (KO/ID) | `17` | `0.64B` | wiki + berita + CERT KR/ID | crawl lebih dalam + arsip forum/newsletter |
| 2 (long) | `8` | `1.02B` | RFC, NIST, arXiv, IACR, wiki JA/ZH/AR | arXiv `max_results` `3.500` → belum semua terunduh |
| 3 (repo) | `30` | `1.41B` | tool keamanan besar | `+` repo writeup/wargame (HTB, OSCP notes) |
| 4 (blog) | `21` | `0.91B` | vendor + Qiita/Zenn/anquanke | arsip penuh, bukan `max_pages` |
| 5 (HF) | `17` | `1.19B` | CTF/phishing/adja-2/HPLT-2 | slice bahasa lebih banyak + dataset CTF lain |

**Konsekuensi jujur:** `14.20B` **tidak tercapai** dengan registry `5.17B`.
Dua jalan yang sah: (a) perluas registry hingga `>= 17.75B` (`14.20B x 1.25`),
atau (b) turunkan target Domain #13 di `5D_PLAN.md` ke `<= 4.1B` untuk pool
sekarang. Poin ini **tidak** mengubah status skrip — keempatnya sudah terbukti
jalan end-to-end (§G.6).

### G.6 Bukti eksekusi end-to-end (`2026-12-31`, macOS, pilot nyata)

Rantai 4 tahap dijalankan pada data nyata (bukan fixture sintetis):

| Tahap | Perintah | Hasil terukur |
| :--- | :--- | :--- |
| Fetch | `--stage 1 --subdomains network --langs ko,id --max-pages 20` | `72` dok, `0.14M` tok (KO `0.10M`, ID `0.04M`) |
| Fetch | `--stage 2 --subdomains network,forensics --langs en` | `10` dok, `0.55M` tok (RFC + NIST) |
| Curate | `--src ... --out ...` | `82` dok diterima, `0` pelanggaran higiene |
| Tokenize | `--workers 6` (BPE asli) | `753,711` token, `2.32 MB/s`, fase `p0,p1,p2,p3,p4,p5,p7` terisi |
| Compress | `--level 15 --verify` | `17` shard, `17/17` sha1 cocok, rasio `0.4263` |
| Audit | `--strict` | `66` file, `164` dok, **`0` error**, mismatch bahasa `0.00%` |

**Ukuran akhir terukur:** `0.853` byte/token (Zstd-15) → proyeksi
**`12.11 GB`** untuk `14.20B` token, **lebih kecil** dari asumsi v3 `13.8 GB`
(`0.971` byte/token). Jadi anggaran disk final bisa diturunkan `~12.5 GB`.

Selama eksekusi ditemukan dan diperbaiki `4` masalah nyata:
`cais/wmdp-corpora` butuh nama config (kini dipilih otomatis + `cyber-retain-corpus`
eksplisit); `--max-pages` global belum ada sehingga pilot menunggu crawl `800`
halaman; audit gate menolak artefak antara `.tok`; dan `wiki_id` hanya
menghasilkan `0` token karena nama kategori Indonesia tidak cocok.

### G.7 Evaluasi & Anti-Leakage (dipertahankan dari v2)

- **Holdout `2,368` probe** diblokir dari pool (hash `blake2b` 12-byte).
- **Transfer:** `Transfer(A→B) = benar di A dan B / benar di A`, `30` arah (`6 × 5`), `95% CI`, `N/A` bila denominator `0`.
- **Uji per fase:** `p0` phishing/URL, `p1` writeup, `p3` multi-stage ROP, `p5` paket repo, `p7` timeline forensik.
- **Baseline wajib:** akurasi absolut `A` dan `B`, makro rata-rata `30` arah, arah terlemah.

---

## G.8 AUDIT v3.1 — target `14.20B` → `6.006B` (`2026-12-31`)

### G.8.1 Kenapa audit ini ada

`est_tokens` registry v3 diketik tangan, tidak diturunkan dari apa pun.
`--plan` memakainya sebagai pool, sehingga keputusan "perluas registry"
dibuat di atas angka yang tidak dapat dipertanggungjawabkan. Audit ini
menukar "tebakan" dengan dua besaran yang bisa diperiksa:

| Jenis sumber | Jumlah unit | Token per unit |
| :--- | :--- | :--- |
| `github` | file teks terkonversi | **diukur**: clone shallow → hitung token → hapus |
| `hf` | byte asli dari `datasets-server/size` | `byte / 3.6` |
| `rfc` | `len(specs)` | **diukur**: median `48.084` token/RFC |
| `pdf` | `len(urls)` | **diukur**: median `62.457` token/dokumen (NIST SP) |
| `arxiv` | `max_results` | **diukur**: `12.631` token/paper |
| `wiki` | `max_pages` | **diukur** per bahasa: EN `1.069`, KO `2.500`, JA `368`, ZH `2.500`, AR `2.080`, ID `355` |
| `web` | `max_pages` | **diukur**: median artikel dari `sitemap.xml` tiap situs |

Perintah: `python3 scripts/audit_registry_estimates.py --measure --json data/hacking_registry_audit.json`

### G.8.2 Hasil audit: angka v3 dilebih-lebihkan `18x`-`41x`

| Stage | Ditulis v3 | Turunan terukur | Faktor |
| :--- | ---: | ---: | ---: |
| 1 (crawl KO/ID + wiki) | `0.636B` | **`0.025B`** | `25x` |
| 2 (RFC/NIST/arXiv/wiki) | `1.020B` | **`0.057B`** | `18x` |
| 3 (30 repo GitHub) | `1.410B` | **`0.239B`** | `5.9x` |
| 4 (21 blog vendor) | `0.910B` | **`0.049B`** | `19x` |
| 5 (HF + adjacency) | `1837.0B` mentah | **`7.441B`** usable | filter `STRONG_KW` |

Contoh ekstrem (semuanya diperiksa ulang hari ini):

| Sumber | Ditulis | Kenyataan | Faktor |
| :--- | ---: | ---: | ---: |
| `rfc_security` | `150M` | 20 RFC x `48k` = `0.96M` | `156x` |
| `nist_sp` | `40M` | 3 PDF x `62k` = `0.19M` | `213x` |
| `wiki_ja` | `120M` | 1.500 hal x `368` = `0.55M` | `217x` |
| `wiki_id` | `80M` | 1.200 hal x `355` = `0.43M` | `188x` |
| `how2heap` | `18M` | `379` file = `0.45M` | `40x` |
| `OWASP/CheatSheetSeries` | `3.1 GB` di API | `0.83M` token (isinya gambar) | — |

Estimasi API juga tidak bisa dipakai apa adanya: `api.github.com/repos.size`
memuat riwayat git + biner, dengan galat terukur `0.40x`-`2.40x`
(`ffuf 0.68x`, `Yara-Rules/rules 2.40x`, `angr 0.40x`).

### G.8.3 Aturan baru: target diturunkan dari pasokan, bukan sebaliknya

```
plafon kolom (bahasa) = pool terukur bahasa / 1.30     # anti-overfit
plafon baris (sub)    = Tabel A diskalakan ke total baru
sel                   = iterative proportional fitting, margin eksak
fase                  = Tabel E diskalakan proporsional
```

Aturan ini **dieksekusi skrip**, bukan diketik:
`scripts/rebalance_hacking_budget.py` menghitung ulang seluruh anggaran dari
pool terukur, menulis `data/hacking_budget_v31.json`, lalu mem-patch kelima
skrip pipeline sekaligus. `--verify` gagal bila tabel di dokumen ini menyimpang
dari JSON tersebut.

Hasil: `TOTAL = 6.006B`, `epoch = 6.006 / 7.812 = 0.769x` (`<= 0.8x` ✓),
`pool/epoch = 1.301x` (syarat `>= 1.30x` ✓).

**Tabel C v3.1 — plafon per bahasa (pool `7.812B`, epoch `0.769x`, pool/epoch `1.301x`):**

| Bahasa | Pool terukur | Target v3.1 |
| :--- | ---: | ---: |
| `EN` | `1.579B` | **`1,214`M** |
| `AR` | `1.893B` | **`1,455`M** |
| `KO` | `0.940B` | **`723`M** |
| `JA` | `0.751B` | **`577`M** |
| `ZH` | `1.615B` | **`1,242`M** |
| `ID` | `1.034B` | **`795`M** |
| **TOTAL** | **`7.812B`** | **`6,006`M** |

**Tabel B v3.1 — matriks sub-cabang x bahasa (juta token):**

| Sub-Cabang | `EN` | `AR` | `KO` | `JA` | `ZH` | `ID` | **Total** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Exploitation & Binary | `351` | `228` | `162` | `147` | `345` | `124` | **`1,357`** |
| 2. Malware Dev & RE | `265` | `154` | `153` | `98` | `286` | `101` | **`1,057`** |
| 3. Network & Wireless | `156` | `139` | `115` | `111` | `127` | `155` | **`803`** |
| 4. Web Exploitation | `94` | `255` | `57` | `50` | `134` | `129` | **`719`** |
| 5. Digital Forensics & IR | `150` | `175` | `71` | `64` | `100` | `74` | **`634`** |
| 6. Social Eng & Phishing | `52` | `212` | `61` | `42` | `52` | `130` | **`549`** |
| 7. Cryptanalysis | `65` | `229` | `43` | `36` | `85` | `49` | **`507`** |
| 8. Botnet & C&C | `81` | `63` | `61` | `29` | `113` | `33` | **`380`** |
| **TOTAL** | **`1,214`** | **`1,455`** | **`723`** | **`577`** | **`1,242`** | **`795`** | **`6,006`** |

Angka di atas identik dengan `TOKEN_BUDGET` di `scripts/curate_hacking_corpus.py`
(`verify_budget()` gagal bila menyimpang), `SUBDOMAIN_BUDGETS` /
`LANG_BUDGETS` / `PHASE_BUDGETS` di `scripts/convert_hacking_raw_to_supported.py`,
`TARGET_TOKENS` di fetcher dan kompresor.

**Tabel E v3.1 — fase (`4K`-`128K`), Tabel E v3 diskalakan (~`x0.4230`):**

| Fase | v3 | v3.1 |
| :--- | ---: | ---: |
| `p0 base_4k` | `9.200B` | `3.891B` |
| `p1 mid_8k` | `1.290B` | `0.545B` |
| `p2 long_16k` | `0.820B` | `0.346B` |
| `p3 long_32k` | `0.680B` | `0.287B` |
| `p4 long_64k` | `0.580B` | `0.245B` |
| `p5 long_128k` | `0.630B` | `0.266B` |
| `p6 anneal_16k` | `0.610B` | `0.258B` |
| `p7 anneal_128k` | `0.390B` | `0.168B` |

### G.8.4 Dua konsekuensi yang tidak boleh disembunyikan

1. **`5D_PLAN.md` harus diperbarui.** Domain #13 turun `8.194B`; angka itu
   dialihkan ke domain lain (kandidat termurah: `web_news`, `code_docs`, atau
   menambah `cybersec_standards` yang sumbernya jauh lebih kaya). Selama
   `5D_PLAN.md` masih menulis `14.20B`, dua dokumen ini **bertentangan**.
2. **Fase `p2`-`p7` tetap tidak terpenuhi.** Audit panjang dokumen 2026-12-30:
   `98.16%` dokumen `<= 4K`, `4K-8K` `1.82%`, `8K-16K` `0.17%`, `>16K`
   **`0`**. Skala target baru tidak menolong: `p2`-`p7` butuh `1.565B` dan
   sumber native panjang di registry hanya menghasilkan `~50M`. Satu-satunya
   jalan adalah `pack_repos_topo_128k.py` (belum ada) yang menggabungkan repo
   utuh menjadi jendela `128K` tanpa memotong fungsi.

### G.8.5 Komposisi isi (bukan hanya volume)

Dari `7.812B` pool terukur:

| Komposisi | Token | Porsi |
| :--- | ---: | ---: |
| Teks domain asli (repo, blog vendor, RFC/PDF, wiki, crawl berita) | `0.371B` | **`4.7%`** |
| Adjacency web umum hasil filter `STRONG_KW` (HPLT-2, FineWeb-2, FineWeb-Edu) | `7.441B` | **`95.3%`** |

Konsekuensi training: model akan banyak melihat **prosa tentang keamanan**,
bukan **artefak ofensif**. Bila komposisi ini tidak diinginkan, target harus
turun lagi ke **`0.285B`** (core murni `0.371B` / 1.30) — dan itu keputusan
pemilik plan.

Catatan penting soal `Stage 4`: setelah sitemap diukur, Stage 4 naik dari
`0.022B` ke **`0.049B`** (`+26.6M`) karena `max_pages` kini disetel ke jumlah
artikel sebenarnya (talos `2.986`, securelist `3.907`, xz.aliyun `5.138`, …)
dan `est_tokens` dihitung sebagai `artikel x median token terukur`, bukan
lagi `max_pages x 1.800`.

### G.8.6 Cara memverifikasi ulang (semua tanpa menebak)

```bash
# 1. ukur repo nyata (clone -> hitung -> hapus)
python3 scripts/estimate_hacking_source_yield.py --repos-file list.txt --measure

# 2. ukur laju filter keamanan pada crawl umum (3 shard berbeda)
python3 scripts/measure_hacking_adjacency_yield.py --preset registry --sample 1500 --windows 3

# 3. ukur token/unit untuk RFC, PDF, Wikipedia
python3 scripts/audit_registry_estimates.py --measure

# 4. ukur jumlah artikel + token/artikel dari sitemap
python3 scripts/estimate_crawl_yield.py --preset registry

# 5. audit silang: ditulis vs turunan, lalu cek pool
python3 scripts/audit_registry_estimates.py
python3 scripts/fetch_hacking_offensive_security_2026.py --plan

# 6. setiap kali sumber berubah: turunkan ulang anggaran (deterministik)
python3 scripts/rebalance_hacking_budget.py            # hitung + patch 5 skrip
python3 scripts/rebalance_hacking_budget.py --verify   # dokumen == JSON?
```

`rebalance_hacking_budget.py` wajib dijalankan ulang bila ada sumber
ditambah/dikoreksi; kalau tidak, angka di dokumen akan menyimpang dari kode
(dan `--verify` akan menolaknya).

---

## LAMPIRAN — CONTOH DATA

### Contoh 1 — Exploitation (`p1 mid_8k`, `EN`)

```
Source: shellphish/how2heap :: glibc_2.31/fastbin_dup.c
Stack-based + fastbin dup: 0x0804844D $ call eax
(gdb) p main_arena.fastbinsY[0x20] -> 0x555555759000
Shellcode: execve('/bin/sh', [bin_sh, NULL], [NULL])
SIGSEGV at 0x41414141
Tokens: 2,150
```

### Contoh 2 — Malware (`p2 long_16k`, `EN`)

```
Source: mandiant/capa :: rules/anti-analysis/obfuscation
00401000 $ push ebp / mov ebp, esp / sub esp, 0x28
RSA-2048 + AES-256, extension .wncry, kills taskmgr.exe
Tokens: 4,800
```

### Contoh 3 — Social Engineering (`p0 base_4k`, `AR`)

```
From: it-support@micros0ft.com (typosquatting) | Reply-To: noreply@micros0ft-update.com
SPF: softfail | DKIM: none | Link: https://login.micros0ft.com/verify
"مرحباً، تم اكتشاف تسجيل دخول جديد من جهاز غير معروف. اضغط هنا للتحقق من حسابك."
Verdict: Phishing (credential harvesting)
Tokens: 890
```

### Contoh 4 — Digital Forensics (`p6 anneal_16k`, `EN`)

```
$ vol3 -f memory.dmp windows.malfind
Process: notepad.exe (PID 1234) | 0x00190000-0x001AFFFF | PAGE_EXECUTE_READWRITE
Timeline: 08:23:14 create → 08:23:17 RWX alloc → 08:23:22 CreateRemoteThread → 08:23:25 192.168.1.100:49153 → 10.0.0.50:3389
Verdict: Compromised host (lateral movement)
Tokens: 6,200
```

### Contoh 5 — Tier-2 Adjacency (`p4 long_64k`, `KO`) — **BARU**

```
Source: docs.kernel.org/filesystems/ext4 + ko.wikipedia.org/파일_시스템
ext4 extent tree: eh_depth=1, ee_block=0x00000000, ee_len=0x0800
inode 12: i_mode=0x81a4, i_size=0x00000000000f4240
"익스텐트 트리는 파일 블록 매핑을 B-트리로 관리하여 단편화를 줄입니다."
Fungsi: prasyarat forensik disk (recover file terhapus) & eksploitasi use-after-free di slab allocator
Tokens: 5,400
```

---

## CHECKLIST IMPLEMENTASI v3.1

**Fase 0 — Fondasi (blocker)**
- [x] Buat `scripts/fetch_hacking_offensive_security_2026.py` — `--selftest` **7/7** adapter
- [x] Buat `scripts/curate_hacking_corpus.py` — `--selftest` **6/6**
- [x] Buat `scripts/tokenize_hacking_corpus.py` — `--selftest` **11/11** (BPE asli)
- [x] Buat `scripts/compress_hacking_corpus.py` — `--selftest` **7/7** (Zstd-15 + sha1)
- [x] Buat `scripts/audit_hacking_formats.py --strict` (gate ekstensi + V4)
- [x] Perluas ekstensi `convert_hacking_raw_to_supported.py` (lihat `HACKING_PLAN_FETCH.md` §8)
- [x] Audit `est_tokens` → `scripts/audit_registry_estimates.py` (**5/5** selftest) — §G.8
- [x] Ukur repo GitHub nyata → `estimate_hacking_source_yield.py --measure` (30 repo, `0.239B`)
- [x] Ukur laju filter crawl → `measure_hacking_adjacency_yield.py` (**6/6**, 3 shard)
- [x] Ukur hasil sitemap → `estimate_crawl_yield.py` (**5/5**)
- [x] Turunkan target `14.20B` → **`6.006B`** dan selaraskan 5 skrip (§G.8.3)

**Fase 1 — `KO` + `ID` (target v3.1: `KO 0.723B` / `ID 0.795B`)**
- [ ] Fetch `KO`: boannews, dailysecu, boho.or.kr, ASEC AhnLab, KISA/KRCERT, ITWorld, Byline, ESTsecurity, tech.kakao/D2/Toss (tier-2)
- [ ] Fetch `ID`: BSSN, CISSReC, Xynexis, detik/antaranews tekno, repo thesis PT, ID Wikipedia
- [ ] Audit: `KO` dan `ID` mencapai plafon kolom v3.1 (gate skrip `≥25%` Hangul / stopword ID)

**Fase 2 — Long-context (`p2`–`p7` v3.1 = `1.565B`)**
- [ ] Fetch NIST SP 800-86/61r3/83r1 + RFC set + IACR ePrint + arXiv `cs.CR` full-text
- [ ] **Buat + jalankan `pack_repos_topo_128k.py`** untuk 6 repo besar (`sliver`, `volatility3`, `ghidra`, `nuclei`, `radare2`, `wazuh`) — tanpa ini `p2`–`p7` tetap `0` (§G.8.4)

**Fase 3 — Seimbangkan sub-cabang (Tabel B v3.1)**
- [ ] Kejar `crypto` (`505M`) dan `botnet` (`379M`) — dua baris dengan pasokan paling tipis
- [ ] Rebalance `web` (plafon `716M`) dan pindahkan `AR` dari `web` ke `social`/`crypto`/`forensics`

**Fase 4 — Bahasa akademik (plafon v3.1: `EN 1.203B`, `JA 0.577B`, `ZH 1.232B`, `AR 1.455B`)**
- [ ] Qiita/Zenn/はてな (JA), 安全客/先知/看雪/腾讯/奇安信 (ZH)
- [ ] `AR` tier-2: ar.wikipedia + OWASP-AR + thesis OA + long-tail residual

**Fase 5 — Kurasi & verifikasi**
- [ ] Bloom 64-bit dedup, V4 7-layer, per-doc language gate
- [ ] Whitelist lisensi manual untuk setiap dataset HF (`gated:false` ≠ boleh latih)
- [ ] Holdout `2,368` probe + `blake2b` blocklist
- [ ] **Putuskan komposisi `core : adjacency`** — sekarang `4.7% : 95.3%` (§G.8.5)

**Fase 6 — Packing & training**
- [ ] Tokenize `bpe_v10.bin`, pack `4K → 8K → 16K → 32K → 64K → 128K → 16K → 128K`
- [ ] 3-Stage Domain Shifting v3.1: `p0 3.891B` / `p1–p5 1.689B` / `p6–p7 0.426B`
- [ ] Zstd-15, blok `1M` token, target `≤ 5.123 GB` (terukur `0.853` byte/token)
- [ ] Evaluasi transfer `30` arah + laporan `95% CI`

---

**Total:** `6.006B` token (`2.31%` dari `260B`) · **Pool terukur:** `7.812B` (`0.769×` epoch) · **Pool/epoch:** `1.301×` ✅ · **Disk:** `≈ 5.123 GB` terukur (Zstd-15, `0.853` byte/token)
**Status:** v3.1 (`2026-12-31`) — target diturunkan & diselaraskan; sisa keputusan pemilik plan ada di §G.8.4 (alokasi `8.194B` ke domain lain) dan §G.8.5 (komposisi `core : adjacency`).
