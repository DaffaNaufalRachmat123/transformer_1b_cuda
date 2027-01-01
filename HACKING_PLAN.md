# HACKING PLAN v3.2 — Domain #13 `unknown` (`6` Bahasa, `8` Fase Context, `14.20B` Token)

> **Status:** **v3.2** (`2026-12-31`) — target **`14.20B`** **dipertahankan**, sesuai `5D_PLAN.md:138`. Audit §G.8 membuktikan pasokan baru `8.155B`, tetapi yang berubah adalah **rencana fetch**, bukan target.
> **Target Model:** 1.37B Parameter (Tier A) — `vocab_10` `98,304` token, `max_seq_len 131,072`
> **Total Budget:** `14.20B` Token (`5.46%` dari `260.00B` — **Domain #13 `unknown_other`** di `5D_PLAN.md`)
> **Bahasa:** `EN`, `AR`, `KO`, `JA`, `ZH`, `ID` *(tidak ada bahasa ke-7)*
> **Fase Context:** `4K` → `8K` → `16K` → `32K` → `64K` → `128K` → `16K Anneal` → `128K Anneal`
> **Zero Distillation:** 100% tulisan manusia (2010–2026), `0%` LLM distilasi, `0%` mesin-terjemah

> ⛔ **GATE PASOKAN — Domain #13 belum boleh masuk training.**
> `epoch` = `14.20B ÷ 8.155B` = **`1.741×`** (syarat `≤ 0.80×`),
> `pool/epoch` = **`0.574×`** (syarat `≥ 1.30×`). Pool wajib **`18.460B`**;
> terukur **`8.155B`**; kekurangan **`10.305B`** (§G.11.3). Target **tidak**
> diturunkan: §G.8.3 v3.1 yang menurunkan ke `6.006B` **dibatalkan** oleh
> pemilik plan (`2026-12-31`). Angka v3.1 dipertahankan **hanya** sebagai
> pembanding hasil ukur (§G.9, §G.10).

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

| Parameter | Nilai v3.2 | Cara hitung |
| :--- | ---: | :--- |
| Budget | `14.20B` | `5D_PLAN.md:138` — target tetap, **bukan** diturunkan dari pasokan |
| **Pool unik terukur** | **`8.155B`** | jumlah `usable` seluruh registry setelah audit (§G.8.2) |
| **Epoch** | **`1.741×`** | `14.20 ÷ 8.125` → **`> 0.8×`** ⛔ **gate tertutup** (butuh pool `18.460B`) |
| **Pool/epoch** | **`0.574×`** | syarat `≥ 1.30×` → kurang **`10.305B`** pasokan (§G.11.3) |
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

> ⚠️ **DIGANTIKAN oleh §G.8 / §G.11 (`v3.2`, `2026-12-31`).** Angka `5.17B` di
> bawah berasal dari `est_tokens` yang diketik tangan. Audit mengukur angka itu
> **dilebih-lebihkan `18x`-`41x`** pada Stage 1/2/4. Kesimpulannya bukan
> "target diturunkan", melainkan **"pasokan yang belum ada"**: target `14.20B`
> dipertahankan (§G.11.1), kekurangan `10.305B` dicatat terbuka (§G.11.3).
> Bagian ini dipertahankan hanya sebagai jejak keputusan.

`--plan` pada fetcher melaporkan jumlah **`est_tokens` registry**, dan angka itu
**lebih kecil** dari pool Tabel C:

| Sumber angka | Pool | Epoch bila target `14.20B` |
| :--- | ---: | ---: |
| Tabel C (`HACKING_PLAN.md`) | `18.47B` | `0.739x` |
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

## G.8 AUDIT (`2026-12-31`) — `est_tokens` registry dibantah pengukuran, target tetap `14.20B`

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

### G.8.3 Aturan v3.1 (dibatalkan) — target diturunkan dari pasokan

```
plafon kolom (bahasa) = pool terukur bahasa / 1.30     # anti-overfit
plafon baris (sub)    = Tabel A diskalakan ke total baru
sel                   = iterative proportional fitting, margin eksak
fase                  = Tabel E diskalakan proporsional
```

Aturan ini **dieksekusi skrip**, bukan diketik:
`scripts/rebalance_hacking_budget.py` menghitung anggaran, menulis
`data/hacking_budget_v31.json`, lalu mem-patch kelima skrip pipeline sekaligus
(`TOKEN_BUDGET`, `SUBDOMAIN/LANG/PHASE_BUDGETS`, `TARGET_TOKENS`,
`verify_phases`). `--verify` gagal bila tabel di dokumen ini menyimpang dari
JSON tersebut.

Hasil saat aturan itu dipakai: `TOTAL = 6.006B`, `epoch = 0.739x`,
`pool/epoch = 1.353x` — seluruh syarat anti-overfit lolos. Itulah basis angka
di §G.9 dan §G.10.

> ⚠️ **Aturan di atas DIBATALKAN pada `2026-12-31` (v3.2).** Menurunkan target
> berarti mengubah `5D_PLAN.md`, dokumen induk yang mengalokasikan `14.20B`
> untuk Domain #13. Pemilik plan memilih arah sebaliknya: **target tetap,
> pasokan yang dikejar.**

Aturan yang berlaku (v3.2, dieksekusi `--demand`):

```
target        = 5D_PLAN.md:138                # 14.200M, tidak berubah
pool wajib    = 1.30 x target per bahasa      # 18.460B
kekurangan    = pool wajib - pool terukur     # 10.305B
gate training = pool >= 18.460B               # BELUM terpenuhi
```

Tabel v3.1 (`6.006B`) sengaja **tidak** diulang di sini supaya tidak ada dua
kebenaran yang beredar; tabel yang berlaku ada di **§G.11.2**. Angka v3.1
masih muncul di §G.9.2, §G.10.3, dan §G.11.3 — di sana ia berfungsi sebagai
**pembanding hasil ukur**, bukan sebagai target.

### G.8.4 Dua konsekuensi yang tidak boleh disembunyikan

1. **`5D_PLAN.md` TIDAK diubah — `HACKING_PLAN.md` yang mengikuti.** Target
   `14.20B` tetap. Yang harus ditanggung plan ini adalah konsekuensinya:
   pool wajib `18.460B` vs terukur `8.155B` → **kekurangan `10.305B`**, dan
   `epoch = 1.741×` sehingga **Domain #13 belum boleh masuk training** sampai
   kekurangan itu ditutup (§G.11.3-§G.11.5). Rencana v3.1 yang mengalihkan
   `8.194B` ke domain lain **dibatalkan**.
2. **Fase `p2`-`p7` belum terpenuhi, tetapi tidak lagi `0`.** Lihat §G.9
   (baseline) dan §G.10 (dipakai sekarang):
   `pack_repos_topo_128k.py --registry hacking` sudah dijalankan pada `62` repo
   ofensif/DFIR (`44.754` dokumen, `987.14M` token BPE) dan menaikkan `p2`-`p7`
   dari `0%` ke **`62.19%`** pada basis v3.1 (`1.570B`) — pada basis v3.2
   (`3.710B`) isinya **`26,31%`** (§G.11.3). `p2` **penuh** pada basis mana pun,
   dan `0` dokumen dibuang. Pasokan repo tetap di bawah kebutuhan, jadi
   kekurangannya **tidak bisa** ditutup dengan packing — packing hanya
   memindahkan token yang sudah ada ke fase panjang, tidak menambah pasokan.

#### G.8.4.1 Koreksi: `estimate_tokens` 19-87% terlalu rendah untuk kode

`convert_hacking_raw_to_supported.estimate_tokens` memakai `rest / 4.0`
(4 karakter per token). BPE asli (`bpe_reference.py`) pada kode sumber
menghasilkan `2.31`-`3.31` byte/token, sehingga estimasi **lebih rendah**
dibanding token nyata:

| Repo | Estimasi heuristik | Token BPE nyata | Faktor |
| :--- | ---: | ---: | ---: |
| `SecLists` | `150.32M` | `312.20M` | `2.08x` |
| `wireshark` | `89.63M` | `144.64M` | `1.61x` |
| `ghidra` | `55.09M` | `81.80M` | `1.48x` |
| `capstone` | `24.65M` | `53.28M` | `2.16x` |
| `wazuh` | `29.19M` | `42.21M` | `1.45x` |
| `rizin` | `15.35M` | `28.65M` | `1.87x` |
| `radare2` | `14.22M` | `25.97M` | `1.83x` |
| `volatility3` | `2.46M` | `2.93M` | `1.19x` |
| **62 repo** | **`552.32M`** | **`982.15M`** | **`1.78x`** |

Konsekuensi: pool inti berbasis kode **diremehkan**, bukan dilebih-lebihkan.
Ini arah galat yang aman untuk anti-overfit, tetapi ukuran `.tok`/`.zst`
harus memakai `982.15M`, bukan `552.32M`.

### G.8.5 Komposisi isi (bukan hanya volume)

Dari `8.155B` pool terukur:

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

## G.9 Hasil packing topologis (2026-12-31, diukur)

`pack_repos_topo_128k.py --registry hacking` sudah **ada dan sudah dijalankan
pada `62` repo**. Ia mengkloning satu repo, menyusun file menurut dependensi
nyata (`import`, `use`, `#include`, `mod`, `require`) dengan Kahn's algorithm —
definisi inti lebih dulu, konsumen/tes belakangan — lalu mengeluarkan jendela
`.jsonl` dengan skema yang sama seperti `curate_hacking_corpus.py` (`subcabang`,
`lang`, `tokens`, `phase_bucket`, `text`). Mode lama (`code`, dipakai
`build_phase_context_corpora_6lang.py`) tidak berubah.

```bash
python3 scripts/pack_repos_topo_128k.py --registry hacking --dry-run
python3 scripts/pack_repos_topo_128k.py --registry hacking            # ~35 menit
python3 scripts/pack_repos_topo_128k.py --registry hacking --tier e6  # 6 repo Tabel E
python3 scripts/pack_repos_topo_128k.py --selftest                    # 8/8
```

### G.9.1 Keluaran nyata (62 repo, jendela tunggal `65.536`) — *baseline*

> Angka di §G.9.1-G.9.2 adalah percobaan **jendela tunggal** yang membuat
> `p2`/`p3`/`p6` kosong. Hasil yang dipakai sekarang ada di **§G.10**
> (jadwal campuran). Bagian ini dipertahankan sebagai pembanding.


`data/hacking_v3_fetch/repos_topo/repos_topo_128k.jsonl` — `2.2 GB`,
**`16.792` dokumen**, **`982.15M` token BPE exact** (`bpe_reference.py`, bukan
estimasi), `0` dokumen di atas `131.072` token. Total `est_tokens` terukur
`552.32M`; faktor realisasi **`1.78x`**.

Sepuluh repo terbesar:

| Repo | Dok | Token BPE | `est_tokens` | Faktor | b/tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `SecLists` | 5.134 | `312.20M` | `150.32M` | `2.08x` | 1.84 |
| `wireshark` | 2.716 | `144.64M` | `89.63M` | `1.61x` | 2.75 |
| `ghidra` | 1.520 | `81.80M` | `55.09M` | `1.48x` | 2.93 |
| `capstone` | 863 | `53.28M` | `24.65M` | `2.16x` | 2.02 |
| `wazuh` | 739 | `42.21M` | `29.19M` | `1.45x` | 3.16 |
| `rizin` | 498 | `28.65M` | `15.35M` | `1.87x` | 2.31 |
| `radare2` | 452 | `25.97M` | `14.22M` | `1.83x` | 2.35 |
| `hashcat` | 303 | `23.80M` | `10.01M` | `2.38x` | — |
| `atomic-red-team` | 505 | `22.31M` | `15.76M` | `1.42x` | 2.84 |
| `john` | 311 | `22.08M` | `10.16M` | `2.17x` | — |
| **62 repo** | **`16.792`** | **`982.15M`** | **`552.32M`** | **`1.78x`** | — |

`frida` menghasilkan `0` dokumen (`8` file saja, tidak ada jendela `>= 16K`);
`Neo23x0/sigma` sengaja dibuang karena duplikat `SigmaHQ/sigma`.

### G.9.2 Efek pada fase panjang (baseline, jendela tunggal)

Gate curate (`3.465` -> `16.038` dokumen, `0.528B` unit heuristik), lalu
tokenisasi BPE penuh:

| Fase | Anggaran | Terisi | Isi | Dokumen ditulis |
| :--- | ---: | ---: | ---: | ---: |
| `p2_long_16k` | `346M` | `310.154` | `0.09%` | — |
| `p3_long_32k` | `287M` | `11.05M` | `3.85%` | — |
| `p4_long_64k` | `245M` | `244.997M` | **`100.00%`** | — |
| `p5_long_128k` | `266M` | `265.977M` | **`99.99%`** | — |
| `p6_anneal_16k` | `258M` | `11.366` | **`0.00%`** | — |
| `p7_anneal_128k` | `168M` | `167.990M` | **`99.99%`** | — |
| **Total** | **`1.570B`** | **`690.33M`** | **`43.97%`** | `11.658` |

`p2`-`p7` naik dari `0%` ke **`43,97%`**, dan tiga fase (`p4`, `p5`, `p7`)
**penuh**. Kompresi Zstd-15: `1.851` shard, `1.38 GB` mentah -> `0.33 GB`
(`ratio 0.2393`), sha1 round-trip **`1.851/1.851`** cocok, `byte/token 0.479`.
Audit `--strict`: `16.038` dokumen, `0` error, mismatch bahasa `0.45%`.

### G.9.3 Konsekuensi yang tidak boleh disembunyikan

1. **`4.380` dokumen dibuang karena fase penuh** (`drop_phase_full`). Dokumen
   `~64K` tidak bisa turun ke `p3` (`32K`) atau `p2` (`16K`), jadi setelah
   `p4`/`p5`/`p7` penuh, sisanya dibuang — sekitar `290M` token kode.
   **Selesai:** `0` dokumen dibuang setelah jadwal campuran (§G.10).
2. **Distribusi jendela tidak cocok dengan anggaran fase.** Satu jendela target
   `65.536` membuat `11.762` dari `16.792` dokumen jatuh di bucket `32K-64K`,
   sehingga hanya `p4`/`p5`/`p7` (kapasitas `679M`) yang terisi. `p2`/`p3`/`p6`
   (kapasitas `891M`) hampir kosong karena pasokan `8K`-`32K` hanya `463`
   dokumen. **Selesai:** jadwal jendela campuran `16K`/`32K`/`64K`/`128K`
   proporsional anggaran fase (§G.10) mengisi `p2` sampai `100%` dan `p2`-`p7`
   ke `62,2%`.
3. **`p6` mustahil penuh dari repo.** `p6` khusus `forensics` dan hanya menerima
   dokumen `<= 16K`; total pasokan forensik `46.5M` (`est`) sehingga plafon
   nyata `p6` sekitar `30%`, bukan `100%`.
4. **Dua sistem satuan yang berbeda dan keduanya benar.** `est_tokens` dan
   `curate` memakai heuristik `chars/4`; `pack` dan `tokenize` memakai BPE
   nyata. Untuk kode/wordlist BPE nyata `1.78x` lebih banyak (`1.84`-`3.31`
   byte/token vs `4.0` asumsi heuristik). Artinya `982.15M` token BPE sesuai
   dengan `552.32M` unit heuristik — konsisten, tetapi `.tok`/`.zst` harus
   dihitung dari angka BPE, bukan dari heuristik.
5. **`SecLists` mengisi `78%` sel `exploitation x EN`** (`312.20M` dari plafon
   `399M`) dengan daftar kata/payload. Ini bukan kebocoran anggaran (sel itu
   memang kosong tanpa `SecLists`), tetapi komposisi isinya perlu diputuskan
   (lihat §G.8.5).

### G.9.4 Empat bug yang ditemukan saat menjalankan ini

1. `pack_repos_topo_128k.py` memakai `CODE_EXTS` (subset) sementara
   `estimate_hacking_source_yield.py --measure` memakai
   `conv.ALL_CONVERTIBLE_EXTS`. Hasil pack jatuh ke `0.38x` dari angka terukur
   dan selisihnya tidak bisa dijelaskan. Kini memakai aturan seleksi yang sama.
2. File `> 150.000` karakter dipotong dan sisanya **dibuang**. Kini dipecah di
   batas baris (`_split_large`).
3. Pemotongan ke `<= 131.072` token memakai `6` iterasi `x0.97` dan masih
   menyisakan `1` dokumen `> 128K`. Kini `40` iterasi `x0.985`; diverifikasi
   maksimum `131.056`.
4. `audit_hacking_formats.py` hanya memeriksa `<root>/data`. Keluaran curate
   berbentuk `<root>/<sub>/<lang>.jsonl`, jadi audit memeriksa **0 dokumen**
   dan tetap mencetak `VERDICT: PASS` — lolos palsu. Kini layout itu dikenali
   (dan ada `--data-dir`), sehingga `16.038` dokumen benar-benar diperiksa.

Tambahan pengaman: `fetch_hacking_offensive_security_2026.py` otomatis
melewati repo yang sudah dikemas topologis (`--keep-topo-overlap` untuk
mematikan). Tanpa ini, `62` repo akan masuk dua kali — sebagai dokumen pendek
dan sebagai jendela panjang — dan dedup exact/MinHash tidak akan menangkapnya
karena ukurannya berbeda, sehingga pool dobel hitung.

---

## G.10 Jadwal jendela campuran (diukur `2026-12-31`)

> ℹ️ Bagian ini **murni hasil ukur**, tidak bergantung pada target. Angka
> "anggaran" di dalamnya memakai basis **v3.1** (`1.570B`) karena itu basis yang
> aktif saat pack dijalankan. Padanan basis **v3.2** (`3.710B`) ada di §G.11.3;
> proporsi jadwalnya tidak berubah, karena porsi adalah **rasio**, bukan absolut.

§G.9.3 butir 2 memberi diagnosis yang benar tetapi belum memperbaiki apa pun.
Perbaikannya sederhana dan tidak menambah sumber data: **keluarkan dokumen
dengan panjang yang memang diminta tiap fase**, bukan satu panjang seragam.

`tokenize_hacking_corpus.route_phase` memilih fase dari panjang dokumen
(`<= 16K -> p2/p6`, `<= 32K -> p3`, `<= 64K -> p4`, `> 64K -> p5/p7`), jadi
mengisi `p2`/`p3`/`p6` hanya bisa dengan dokumen sepanjang itu.

```bash
python3 scripts/pack_repos_topo_128k.py --registry hacking                # default: campuran
python3 scripts/pack_repos_topo_128k.py --registry hacking --schedule single  # reproduksi §G.9
```

### G.10.1 Kelas jendela dan porsinya

Porsi tiap kelas = **jumlah anggaran fase yang dilayaninya ÷ panjang kelas**
(satuan token, bukan jumlah dokumen), lalu dibulatkan ke siklus `100` dokumen
dengan *largest remainder* dan dise-bar merata (Bresenham) supaya tidak
`70` dokumen `w16k` berurutan.

| Kelas | Panjang | `min`-`target`-`max` | Fase | Dok/siklus | Porsi token | Anggaran v3.1 | Anggaran v3.2 |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `w16k` | `16K` | `8.193`-`13.654`-`16.384` | `p2` (non-forensics), `p6` (forensics) | `70` | `38,9%` | `604M` | `1.430M` |
| `w32k` | `32K` | `16.385`-`27.307`-`32.768` | `p3` | `17` | `18,9%` | `287M` | `680M` |
| `w64k` | `64K` | `32.769`-`54.614`-`65.536` | `p4` | `7` | `15,6%` | `245M` | `580M` |
| `w128k` | `128K` | `65.537`-`109.227`-`131.072` | `p5`, `p7` (forensics/exploitation) | `6` | `26,7%` | `434M` | `1.020M` |

`piece` = 1/6 jendela, `target` = 5/6 jendela. Dengan potongan sekecil itu
jendela di bawah `min` tidak mungkin melompati `max`, sehingga dokumen tidak
pernah gagal masuk kelasnya sendiri. Total anggaran yang dilayani `1.570B` (v3.1) atau `3.710B` (v3.2) — porsi tiap
kelas sama di kedua basis.

### G.10.2 Keluaran nyata (62 repo, jadwal campuran)

`44.754` dokumen, **`987,14M` token BPE** (`1,79x` dari `552,32M` terukur),
`5` pemotongan paksa (`0,01%`), `44.735` dokumen (`99,96%`) `>= 8K` token.
Berkas `2,2 GB`.

| Kelas | Dokumen | Token | Rentang | Fase |
| :--- | ---: | ---: | ---: | :--- |
| `w16k` | `31.266` | `378,22M` | `8.193`-`16.384` | `p2`/`p6` |
| `w32k` | `7.618` | `185,85M` | `16.385`-`32.768` | `p3` |
| `w64k` | `3.158` | `154,99M` | `32.769`-`65.536` | `p4` |
| `w128k` | `2.712` | `268,08M` | `65.537`-`131.072` | `p5`/`p7` |
| **Total** | **`44.754`** | **`987,14M`** | — | — |

Distribusi bucket panjang: `8K-16K` `31.263`, `16K-32K` `7.611`,
`32K-64K` `3.155`, `64K-128K` `2.706`, `< 8K` `19` (hanya ekor repo).

### G.10.3 Efek pada fase panjang (basis v3.1; padanan v3.2 di §G.11.3)

Curate `44.260` dokumen diterima (`0,548B` unit heuristik; `exact=0`,
`near=107`, `lang=100`, `higiene=287`; retensi `98,9%`), lalu tokenisasi BPE
penuh:

| Fase | Anggaran | Sebelum (§G.9) | Sesudah | Isi |
| :--- | ---: | ---: | ---: | ---: |
| `p2_long_16k` | `346M` | `310.154` | **`345.999.726`** | **`100,00%`** |
| `p3_long_32k` | `287M` | `11,05M` | **`188,11M`** | `65,54%` |
| `p4_long_64k` | `245M` | `244,99M` | **`153,20M`** | `62,53%` |
| `p5_long_128k` | `266M` | `265,98M` | **`142,97M`** | `53,75%` |
| `p6_anneal_16k` | `258M` | `11.366` | **`24,81M`** | `9,62%` |
| `p7_anneal_128k` | `168M` | `167,99M` | **`121,00M`** | `72,02%` |
| **`p2`-`p7`** | **`1.570B`** | **`690,33M`** (`43,97%`) | **`976,09M`** | **`62,19%`** |

`p2`-`p7` naik `43,97%` -> **`62,19%`**, `p2` **penuh**, dan **`0` dokumen
dibuang** (dulu `4.380`). Total `.tok` `976.180.366` token.

Kompresi Zstd-15: `25.086` shard, `1,95 GB` mentah -> `0,47 GB`
(`ratio 0,2411`), sha1 round-trip **`25.086/25.086`** cocok,
`byte/token 0,482` -> proyeksi `6,006B` = **`2,90 GB`**; pada target v3.2
`14,20B` = **`6,84 GB`** (batas atas prosa `0,853` -> `12,11 GB`). Audit `--strict`:
`44.260` dokumen, `0` error, `0` warning, mismatch bahasa `0,45%`.

### G.10.4 Sisa kekurangan dan sebabnya

Selisih `1.570B - 976,09M` = **`594M`** token **tidak bisa** ditutup dari repo:
pasokan BPE seluruh `62` repo hanya `987,14M`, dan itu sudah terpakai
seluruhnya. Artinya:

1. **`p6` (`9,62%`) tetap terbatas struktur.** `p6` hanya menerima `forensics`
   `<= 16K`; pasokan forensik `<= 16K` di repo nyata hanya `24,81M` dari
   anggaran `258M`. Plafon nyatanya `~10%`, bukan `30%` seperti dugaan di
   §G.9.3 butir 3. Penutupnya harus `forensics` non-repo (laporan IR, NIST
   SP 800-86/61r3, blog DFIR) yang dipotong `<= 16K`.
2. **`p5` (`53,75%`) dan `p4` (`62,53%`) dibatasi porsi jadwal, bukan pasokan.**
   Porsinya memang `26,7%`/`15,6%` dari total; kalau porsinya dinaikkan, `p2`
   yang sudah penuh akan tumpah. Jadi menaikkan `p4`/`p5` berarti menambah
   pasokan repo, bukan mengubah jadwal.
3. **Kekurangan `594M` itu pekerjaan Stage 2/4**, bukan packing: NIST SP
   800-86/61r3/83r1, RFC, IACR ePrint, arXiv `cs.CR` full-text, dan blog vendor
   (`securelist`, `talos`, `unit42`, `checkpoint`, `xz_aliyun_zh`). Packing
   hanya memindahkan token yang sudah ada ke fase panjang — ia tidak menambah
   pasokan, dan itu terbukti: `987,14M` masuk, `976,09M` keluar, `0` dibuang.

### G.10.5 Tiga bug yang ditemukan saat mengimplementasikan jadwal ini

1. **Batas potongan dibaca saat file dibaca, bukan saat potongan ditulis.**
   `parts = _split_large(txt, lim["piece"])` dihitung sekali per file; kalau
   kelas berganti di tengah file, potongan sepanjang `w128k` (`40K` karakter)
   masuk ke jendela `w16k` dan terpaksa dipotong di `cap` — `774` dokumen
   (`1,7%`) kehilangan ekor. Kini pemecahan terjadi di dalam `emit`, mengikuti
   kelas yang sedang berjalan: pemotongan turun ke `5`.
2. **Cabang "tidak muat" hanya diperiksa bila buffer sudah terisi.** Pada
   buffer kosong, potongan `18,7K` token langsung masuk jendela `w16k`
   (`cap 16.384`) tanpa pemeriksaan. Kini pemeriksaan `pt > max - buf_toks`
   berlaku juga untuk buffer kosong.
3. **Pemecahan tidak dijamin maju -> `RecursionError`.** `stop = min(len, limit)`
   membuat `chunk[:stop] == chunk` untuk file satu-baris, sehingga rekursi
   tak berujung dan pack mati di `nmap` (`RecursionError: maximum recursion
   depth exceeded`, `989` lapis). Kini `stop` dipaksa `< len(chunk)` dengan
   `stop = max(1, min(len(chunk) - 1, limit))`.

Ketiganya hanya muncul pada data nyata: `SecLists` (wordlist satu-baris) dan
`nmap` (file minified) tidak pernah terpakai di selftest sintetis, jadi
`--selftest` 12/12 lulus sementara pack penuh gagal. Sekarang selftest menguji
pula siklus, porsi token, dan pemetaan `min`/`target`/`max` ke fase.

---

## G.11 Target `14.20B` dipertahankan (v3.2, keputusan `2026-12-31`)

### G.11.1 Keputusan dan alasannya

Audit §G.8 tidak salah: `est_tokens` registry memang dilebih-lebihkan
`18x`-`41x`, dan pasokan terukur hanya `8.155B`. Yang diperdebatkan adalah
**arah koreksinya**.

| Arah | Konsekuensi |
| :--- | :--- |
| Turunkan target ke `6.006B` (v3.1) | Dokumen konsisten hari ini, tetapi `5D_PLAN.md` harus diubah dan `8.194B` dialihkan ke domain lain |
| **Pertahankan `14.20B` (v3.2, dipilih)** | `5D_PLAN.md` tidak diubah; `HACKING_PLAN.md` menanggung **kekurangan `10.305B`** dan menutupnya lewat fetch |

`5D_PLAN.md` adalah dokumen induk; `HACKING_PLAN.md` adalah pelaksana salah satu
domainnya. Karena itu angka induk yang menang, dan kekurangan pasokan dicatat
sebagai **utang fetch**, bukan alasan menurunkan target.

Perintah yang menghasilkan seluruh tabel di bawah (jalankan ulang setiap kali
registry berubah, jangan diketik):

```bash
python3 scripts/rebalance_hacking_budget.py --demand            # hitung + patch skrip
python3 scripts/rebalance_hacking_budget.py --demand --emit-md  # cetak tabel
python3 scripts/rebalance_hacking_budget.py --verify            # cek dokumen ini
```

### G.11.2 Tabel yang berlaku (v3.2)

Tabel ini **identik dengan Tabel A/B/C/E v3 di awal dokumen** — target tidak
berubah, jadi bentuk alokasinya juga tidak berubah. Bedanya hanya satu: dulu
tabel itu dianggap didukung pasokan `18.47B`; sekarang terbukti pasokannya
`8.155B`, dan selisihnya dinyatakan terbuka di Tabel G.

**Tabel C v3.2 — target per bahasa (pool `8.155B`, epoch `1.741x`, pool/epoch `0.572x`):**

| Bahasa | Pool terukur | Target v3.2 |
| :--- | ---: | ---: |
| `EN` | `1.892B` | **`2,360`M** |
| `AR` | `1.893B` | **`3,190`M** |
| `KO` | `0.940B` | **`2,440`M** |
| `JA` | `0.751B` | **`2,330`M** |
| `ZH` | `1.615B` | **`2,160`M** |
| `ID` | `1.034B` | **`1,720`M** |
| **TOTAL** | **`8.155B`** | **`14,200`M** |

**Tabel B v3.2 — matriks sub-cabang x bahasa (juta token):**

| Sub-Cabang | `EN` | `AR` | `KO` | `JA` | `ZH` | `ID` | **Total** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Exploitation & Binary | `680` | `500` | `550` | `600` | `600` | `270` | **`3,200`** |
| 2. Malware Dev & RE | `520` | `340` | `520` | `400` | `500` | `220` | **`2,500`** |
| 3. Network & Wireless | `290` | `290` | `370` | `420` | `210` | `320` | **`1,900`** |
| 4. Web Exploitation | `190` | `570` | `200` | `210` | `240` | `290` | **`1,700`** |
| 5. Digital Forensics & IR | `290` | `380` | `240` | `260` | `170` | `160` | **`1,500`** |
| 6. Social Eng & Phishing | `100` | `460` | `200` | `170` | `90` | `280` | **`1,300`** |
| 7. Cryptanalysis | `130` | `510` | `150` | `150` | `150` | `110` | **`1,200`** |
| 8. Botnet & C&C | `160` | `140` | `210` | `120` | `200` | `70` | **`900`** |
| **TOTAL** | **`2,360`** | **`3,190`** | **`2,440`** | **`2,330`** | **`2,160`** | **`1,720`** | **`14,200`** |

**Tabel E v3.2 — fase (`4K`-`128K`):**

| Fase | v3 | v3.2 |
| :--- | ---: | ---: |
| `p0 base_4k` | `9.200B` | `9.200B` |
| `p1 mid_8k` | `1.290B` | `1.290B` |
| `p2 long_16k` | `0.820B` | `0.820B` |
| `p3 long_32k` | `0.680B` | `0.680B` |
| `p4 long_64k` | `0.580B` | `0.580B` |
| `p5 long_128k` | `0.630B` | `0.630B` |
| `p6 anneal_16k` | `0.610B` | `0.610B` |
| `p7 anneal_128k` | `0.390B` | `0.390B` |

**Tabel G v3.3 — kekurangan pasokan per bahasa (target `14,200`M, headroom `1.30`):**

> **Diganti `2027-01-01`.** Angka v3.2 memakai `STRONG_KW` dari sampel
> **1.500 baris**; angka v3.3 memakai **10.000 baris/config** pada offset
> tersebar merata, dua korpus per bahasa, dengan selang Wilson 95%
> (`scripts/measure_hacking_scan_rate.py`, §G.14).

| Bahasa | Target | Pool dibutuhkan | Pool terukur | Kekurangan | Lolos filter | Token mentah harus dipindai |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `EN` | `2,360`M | `3.068B` | `1.910B` | **`+1,158`M** | `0.301%` | `385B` |
| `AR` | `3,190`M | `4.147B` | `1.896B` | **`+2,251`M** | `1.614%` | `139B` |
| `KO` | `2,440`M | `3.172B` | `0.945B` | **`+2,227`M** | `0.951%` | `234B` |
| `JA` | `2,330`M | `3.029B` | `0.751B` | **`+2,278`M** | `0.386%` | `591B` |
| `ZH` | `2,160`M | `2.808B` | `1.616B` | **`+1,192`M** | `0.150%` | `795B` |
| `ID` | `1,720`M | `2.236B` | `1.037B` | **`+1,199`M** | `0.318%` | `377B` |
| **TOTAL** | **`14,200`M** | **`18.460B`** | **`8.155B`** | **`+10,305`M** | — | **`2.521T`** |

### G.11.3 Dampak ke hasil terukur (`976.180.366` token, §G.10)

Angka isi di §G.10.3 memakai basis v3.1 (`1.570B`). Dengan basis v3.2
(`3.710B`) hasil yang **sama** terbaca seperti ini:

| Fase | Target v3.2 | Terisi (§G.10) | Isi | Kurang |
| :--- | ---: | ---: | ---: | ---: |
| `p0_base_4k` | `9.200B` | `10.345` | `0,00%` | `9.199.989.655` |
| `p1_mid_8k` | `1.290B` | `75.722` | `0,01%` | `1.289.924.278` |
| `p2_long_16k` | `820M` | `345.999.726` | **`42,20%`** | `474.000.274` |
| `p3_long_32k` | `680M` | `188.111.712` | `27,66%` | `491.888.288` |
| `p4_long_64k` | `580M` | `153.203.703` | `26,41%` | `426.796.297` |
| `p5_long_128k` | `630M` | `142.973.261` | `22,69%` | `487.026.739` |
| `p6_anneal_16k` | `610M` | `24.808.620` | `4,07%` | `585.191.380` |
| `p7_anneal_128k` | `390M` | `120.997.277` | `31,02%` | `269.002.723` |
| **`p2`-`p7`** | **`3.710B`** | **`976.094.299`** | **`26,31%`** | **`2.733.905.701`** |
| **TOTAL** | **`14.200B`** | **`976.180.366`** | **`6,87%`** | **`13.223.819.634`** |

Yang **tidak** berubah oleh perpindahan basis: `p2` tetap fase dengan isi
tertinggi, `p6` tetap terendah, dan `0` dokumen dibuang. Yang berubah hanya
pembacanya — `62,19%` menjadi `26,31%` untuk himpunan fase yang sama.

### G.11.4 Peta jalan penutupan `10.305B`

Kekurangan terbesar ada di `AR` (`+2.254M`), `JA` (`+2.278M`), dan `KO`
(`+2.232M`) — ironisnya tiga bahasa yang **paling mahal** dipindai, karena
filter domainnya paling ketat (`JA 0.200%`, `ZH 0.133%`).

Per stage, hari ini:

| Stage | Isi terukur | Sifat pasokan |
| :--- | ---: | :--- |
| 1 crawl KO/ID + wiki | `0.025B` | orde megabyte, bukan miliar — crawl 10x lebih dalam pun tak sampai `0.3B` |
| 2 RFC/NIST/arXiv/IACR | `0.057B` | `20` RFC + `3` PDF; arXiv `--max_results` belum penuh, IACR ePrint belum diambil |
| 3 repo GitHub `62` | `0.987B` | **sudah habis**, `0` dokumen dibuang (§G.10) |
| 4 blog vendor `21` | `0.049B` | dibatasi `max_pages`, bukan arsip penuh |
| 5 HF + adjacency | `7.441B` | satu-satunya sumber berskala: `1.837B` token mentah dipindai, lolos `0,405%` |

Konsekuensi aritmetiknya jelas: `10.305B` **tidak mungkin** datang dari Stage
1/2/4 yang totalnya `0.131B`. Ia harus datang dari perluasan Stage 5 (sweep HF
per bahasa) ditambah Stage 2 full-text. Dengan tingkat lolos filter terukur,
itu berarti memindai **`2.596T`** token mentah — dan `~78%` di antaranya
(`1.139B` untuk `JA` + `897B` untuk `ZH`) hanya untuk dua bahasa.

Itu sebabnya v3.2 menyebut target `14.20B` sebagai **aspirasi multi-tahap**,
bukan pekerjaan satu sprint. Sebelum sweep itu dijalankan, tidak ada gunanya
memoles packing: `987,14M` sudah masuk dan `976,09M` sudah keluar, `0` dibuang.

### G.11.5 Gate training (mengikat)

Domain #13 **tidak boleh** masuk training selama salah satu belum terpenuhi:

1. `pool_total >= 18.460B` (agar `epoch <= 0.80×`);
2. per bahasa, `pool[lang] >= 1.30 × target[lang]` (kolom Tabel G);
3. `rebalance_hacking_budget.py --demand --verify` melaporkan `feasible`.

Selama gate tertutup, hasil §G.10 (`976.180.366` token, `25.086` shard,
`0,47 GB`, sha1 `25.086/25.086`) tetap disimpan sebagai **pilot terverifikasi** —
tidak dibuang, tetapi tidak boleh menjadi satu-satunya sumber Domain #13.

Bila setelah sweep penuh gate tetap tidak tercapai, opsi menurunkan target
kembali ke meja pemilik plan — dengan Tabel G sebagai bukti, bukan dengan
`est_tokens` seperti v3.

---

## G.12 Stage 2 full-text — dijalankan dan diukur (`2026-12-31`)

§G.11.4 menyebut Stage 1/2/4 hanya menyumbang `0,131B`, tetapi itu **estimasi**.
Bagian ini menggantinya dengan hasil ukur: apa yang benar-benar bisa diambil,
berapa token BPE nyata, dan fase mana yang bergerak.

### G.12.1 Hasil per sumber

| Sumber | Status | Dok | BPE | Fase yang terisi |
| :--- | :--- | ---: | ---: | :--- |
| `rfc_security` (20 RFC) | ✅ berhasil | `19` | `1.027.498` | `p1`, `p3`, `p4`, `p5` |
| `nist_sp` (800-86 / 61r3 / 83r1) | ✅ berhasil | `3` | `174.749` | `p3`, `p4`, `p7` |
| `arxiv_forensics` (pilot `0,4M`) | ✅ berhasil | `22` | `523.363` | **`p6`**, `p3`, `p4` |
| `iacr_eprint` | ❌ **Cloudflare `403`** | `5` | `~5K` | hanya halaman *listing*, bukan paper |
| `jstage_security_ja` | ❌ tidak merespons | `1` | `~6K` | hanya beranda |
| **TOTAL terukur** | | **`53`** | **`1.630.710`** | |

`iacr_eprint` dan `jstage_security_ja` **tidak bisa** dipakai sebagai full-text:
PDF IACR dijaga Cloudflare (`HTTP 403`, halaman "Just a moment…"), J-STAGE
mengembalikan koneksi kosong. Keduanya tetap dicatat sebagai sumber *abstract-only*
(Tier-2), bukan sumber token.

### G.12.2 Fase yang bergerak (basis `14,20B`)

| Fase | Sebelum | Setelah Stage 2 | Isi |
| :--- | ---: | ---: | ---: |
| `p3_long_32k` | `188.111.712` | `188.538.774` | `27,73%` |
| `p4_long_64k` | `153.203.703` | `153.938.404` | `26,54%` |
| `p5_long_128k` | `142.973.261` | `143.256.806` | `22,74%` |
| `p6_anneal_16k` | `24.808.620` | `24.869.645` | `4,08%` |
| `p7_anneal_128k` | `120.997.277` | `121.101.577` | `31,05%` |

### G.12.3 Kesimpulan yang mengikat: Stage 2 **tidak** menutup `10,305B`

`1.630.710` token adalah **`0,011%`** dari target `14,20B`. Bahkan bila arXiv
diambil penuh, plafonnya tetap kecil:

| Sumber | Plafon realistis | Alasan |
| :--- | ---: | :--- |
| RFC | `~1,0M` | hanya `~8.700` RFC, sebagian besar pendek; yang relevan `~200` |
| NIST SP | `~0,17M` | `3` dokumen yang relevan |
| arXiv `cs.CR` + DFIR | `~44M` + `~18M` | `max_results` × panjang paper; itu batas API, bukan batas niat |
| **Total Stage 2** | **`~63M`** | **`0,44%`** dari `14,20B` |

Jadi angka `2.596T` token mentah di Tabel G **tidak** bisa digantikan Stage 2.
Kekurangan `10,305B` hanya bisa datang dari **perluasan Stage 5** (sweep HF
per bahasa, laju lolos filter `0,133%`-`2,530%`). Stage 2 tetap dijalankan karena
ia satu-satunya sumber yang menyentuh `p4`/`p6`/`p7` dengan dokumen **native
panjang** — tetapi kontribusinya orde megabyte, bukan miliar.

### G.12.4 Batas struktural `p6` (temuan baru)

`p6_anneal_16k` hanya menerima dokumen `<= 16.384` token dengan
`subdomain == forensics`. Itu irisan yang sangat sempit: paper arXiv forensik
`~10K`-`14K` token lolos, tetapi NIST (104K) dan RFC (60K-116K) tidak.

Dari `22` dokumen `arxiv_forensics` pilot, hanya **`5`** (`23%`) jatuh ke `p6`.
Dengan plafon `~6.000` paper DFIR di arXiv, `p6` realistis berhenti di
**`~17M`** token — yaitu **`2,8%`** dari anggaran `610M`. `p6` **tidak bisa**
dipenuhi pada target `14,20B` dari sumber full-text mana pun yang tersedia.

### G.12.5 Dua bug yang ditemukan dan diperbaiki

| Bug | Gejala | Perbaikan |
| :--- | :--- | :--- |
| `--force` menulis ulang ke file yang sama | `nist_sp` jadi `4` dok untuk `3` PDF (duplikat `800-86`) | `Sink._seed_seen()` memuat hash dari `<root>/<sub>/<lang>.jsonl` yang sudah ada |
| `got = sink.tokens` memakai total **global** | sumber ke-2 dst. langsung terpotong: `nist_sp` cuma dapat `1` dari `3` PDF saat dijalankan setelah `rfc_security` | `Sink.base_tokens` diset di `run()`; semua adapter memakai `sink.tokens - sink.base_tokens` |

Bug kedua menjelaskan kenapa `nist_sp` tampak "cap `0M`": `187.371` sudah terlampaui
oleh `815K` milik `rfc_security` sebelum NIST mulai. Setelah perbaikan, batas
berlaku **per sumber**, bukan per proses.

---

## G.13 Stage 5 — panen HF lewat `datasets-server` (`2027-01-01`)

Stage 5 adalah satu-satunya sumber berskala, jadi §G.12 menyimpulkan `10,305B`
harus datang dari sini. Bagian ini mencatat apa yang berhasil, apa yang gagal,
dan **koreksi angka** yang dipakai Tabel G.

### G.13.1 Ukuran sebenarnya `HPLT2.0_cleaned`

Diambil dari `datasets-server/size`, bukan `est_tokens`:

| Config | Baris | Ukuran | Target bahasa |
| :--- | ---: | ---: | :--- |
| `kor_Hang` | `38.866.835` | `121,4 GB` | `KO` |
| `ind_Latn` | `98.141.856` | `228,2 GB` | `ID` |
| `jpn_Jpan` | `417.708.183` | `1.339,3 GB` | `JA` |
| `zho_Hans` | `1.246.525.955` | `4.307,4 GB` | `ZH` |
| `ara_Arab` | — | — | `AR` |

`eng_Latn` **tidak ada** di koleksi ini (Inggris ada di koleksi terpisah), jadi
Stage 5 hanya melayani `AR/KO/JA/ZH/ID`.

### G.13.2 Kegagalan streaming, dan jalan keluarnya

| Pendekatan | Hasil terukur |
| :--- | :--- |
| `datasets` streaming (`load_dataset(..., streaming=True)`) | **menggantung**: `2j13m`, `0` koneksi TCP, CPU `0%`, berhenti di `140` dok / `0,51M`; log `Got disconnected from remote data host. Retrying in 5sec [1/20]` |
| `datasets-server` `/filter` | **jalan**: `1.363` dok / `4,00M` token dalam `356s` |

Rasionya **`~41×` lebih cepat** (`274` → `11.200` token/detik), dan yang penting:
`/filter` menyaring di sisi server sehingga tidak ada `3,3 GB` shard yang
terunduh. Streaming tetap harus menarik parquet penuh walau hanya butuh
`2.000` baris.

### G.13.3 Batas `/filter`: `partial=True`

`num_rows_total` untuk `"text" LIKE '%악성코드%'` di `kor_Hang` hanya `2.437`
padahal config-nya `38,9M` baris. Artinya server memindai **sebagian** file dan
nilai itu adalah **plafon halaman yang tersedia**, bukan jumlah sebenarnya.
Konsekuensi: `/filter` bagus untuk memanen apa yang terindeks, tetapi tidak bisa
dipakai untuk menyatakan "pasokan `KO` habis".

### G.13.4 Inkonsistensi yang diperbaiki: `SECURITY_KW` vs `STRONG_KW`

`emit()` semula hanya menggating kunci `hf_fineweb`/`hf_hplt`, sehingga sumber
baru `hf_filter` **lolos tanpa gate apa pun**. Sampel acak menunjukkan presisi
`~33%`: siaran pers tablet dan berita update Windows ikut masuk. Setelah gate
dipindah ke `STRONG_KW` (sesuai aturan plan sendiri: "sumber Tier-2 WAJIB cocok
STRONG"), presisi sampel naik ke **`~75%`** dan volume turun wajar.

| Kondisi | Dok | Token | Waktu | Presisi sampel |
| :--- | ---: | ---: | ---: | ---: |
| tanpa gate | `1.363` | `4,00M` | `356s` | `~33%` |
| `STRONG_KW` | `489` | `1,50M` | `86s` | `~75%` |

### G.13.5 Yang harus dikoreksi dari Tabel G

Tabel G memakai laju `STRONG_KW` dari sampel **1.500 baris** per config, sehingga
`ZH 0,133%` = `2/1500` dan `JA 0,200%` = `3/1500`. Angka `2,596T` token mentah
di sana adalah **ekstrapolasi dari sampel sangat kecil** dan harus dibaca
sebagai indikasi orde besaran, bukan angka pasti. Panen `/filter` di §G.13.6
memberi ukuran langsung yang lebih dapat dipercaya.

### G.13.6 Hasil panen `/filter` (semua bahasa, `2027-01-01`)

Dijalankan dengan gate `STRONG_KW`, `--force`, cap `80M`-`120M` per bahasa:

| Bahasa | Dok | Token | Berhenti karena |
| :--- | ---: | ---: | :--- |
| `AR` | `8.368` | `128,632M` | kata kunci habis (cap `400M` tidak tercapai) |
| `KO` | `10.876` | `42,974M` | kata kunci habis (cap `120M` tidak tercapai) |
| `JA` | `1.462` | `7,127M` | tidak diketahui (§G.13.7) |
| `ZH` | `1.462` | `3,704M` | tidak diketahui (§G.13.7) |
| `ID` | `510` | `2,119M` | 1 kata kunci gagal (`RuntimeError`); angka understated |
| **TOTAL** | **`22.678`** | **`184,556M`** | |

`AR` butuh **dua** putaran: putaran pertama berhenti di cap `80M`, lalu
dilanjutkan dengan cap `400M` dan berhenti sendiri di `128,632M` — jadi
plafon `AR` dari `/filter` adalah **`~128,6M`**, tertinggi di antara kelima
bahasa, padahal `AR` adalah kekurangan terbesar (`+2.254M`).

Dua angka antara yang sempat salah dan sudah dikoreksi: `AR` pernah terbaca
`2` dok (diukur sebelum run selesai) dan total pernah dilaporkan `135,949M`
(sebelum putaran kedua `AR`). Nilai final di atas diambil dari file `*.jsonl`,
bukan dari log proses.

### G.13.7 `JA` dan `ZH` berhenti di angka yang sama — **penyebab belum pasti**

`JA` dan `ZH` sama-sama berhenti di **tepat `1.462` dokumen**, padahal cap-nya
`120M` token dan `JA` baru memakai `7,13M`. Dua kemungkinan:

1. **Jendela pindai server** — `/filter` hanya memindai sebagian file, sehingga
   `num_rows_total` kecil dan cepat habis;
2. **Rate-limit** — `datasets-server` pernah mengembalikan `503`
   (`the dataset index is loading`) dan, pada percobaan verifikasi berikutnya,
   **seluruh** kueri mengembalikan `None` (diblokir setelah banyak permintaan).

Saya **tidak** bisa memisahkan keduanya: verifikasi ulang yang seharusnya
menjawabnya justru terkena blokir. Karena itu klaim "batas jendela" di versi
sebelum bagian ini **diturunkan** menjadi "belum terverifikasi".

Yang **terverifikasi** justru sebaliknya untuk `AR`: dengan cap `80M`, `AR`
mencapai `80,024M` — artinya pasokannya **jauh di atas** `KO` dan tidak dibatasi
jendela scan. Jadi `/filter` **bukan** sampler seragam; hasilnya bergantung pada
config, dan generalisasi "sampler, bukan harvester" terlalu cepat diambil.

Presisi yang terukur (§G.13.4) tetap berlaku: `~75%` dari sampel acak benar-benar
membahas insiden atau teknik ofensif.

### G.13.8 Status jujur terhadap `10,305B`

| Sumber | Terukur | Porsi kebutuhan |
| :--- | ---: | ---: |
| Stage 2 full-text (§G.12) | `1,63M` | `0,016%` |
| Stage 5 `/filter` (§G.13.6) | `184,56M` | `1,79%` |
| **Total baru** | **`186,19M`** | **`1,80%`** |

Sisa `10,15B` hanya bisa datang dari unduh massal HPLT (`~6 TB` untuk 4 bahasa,
belum termasuk `AR`). Pada laju unduh terukur `~1,8 MB/s` itu **`~38 hari`
nonstop**; pada `20 MB/s` masih `~3,4 hari`. Disk `16 GB` bebas, jadi arus harus
diproses stream-hapus, bukan disimpan.

Angka itu **bukan** alasan menurunkan target — tetapi juga bukan pekerjaan yang
bisa diselesaikan di sesi ini. Target `14,20B` tetap, gate `pool >= 18,460B`
tetap tertutup, dan Domain #13 tetap **tidak boleh** masuk training.

---

## G.14 `P2` — laju filter diukur ulang `10.000` baris/config (`2027-01-01`)

### G.14.1 Kenapa §G.13.5 tidak cukup

§G.13.5 sudah mengakui bahwa `SCAN_RATE` di Tabel G berasal dari sampel
`1.500` baris, sehingga `ZH 0,133%` = `2/1500` dan `JA 0,200%` = `3/1500`.
Yang tidak dinyatakan di sana: selang kepercayaan 95% Wilson untuk `3/1500`
adalah **`0,07%`–`0,58%`** — rentang `8×`. Seluruh peta jalan `10,305B`
bergantung pada angka itu, jadi ia tidak boleh tetap berupa tebakan.

### G.14.2 Yang diukur

`scripts/measure_hacking_scan_rate.py` (baru, selftest `24/24`):

- `/info` memberi `num_examples` dan `num_bytes` **sebenarnya** (`partial=False`);
- `/rows` memberi baris pada `offset` yang **disebar merata** — baris berurutan
  berasal dari satu WARC yang sama, jadi bias;
- tiap baris dihitung: byte UTF-8, token BPE asli (`vocab_10`), dan lolos
  `STRONG_KW` (gate yang sama dengan `hf_filter`);
- `10.000` baris per config, dua korpus per bahasa, selang Wilson `95%`;
- pasokan dihitung **dua jalur** (metadata `num_bytes` vs byte/baris terukur);
  keduanya sepakat dalam `3%`, jadi angka byte/baris yang dipakai.

Temuan sampingan yang penting: `STRONG_KW` **sudah** memuat pola `JA`, `ID`, dan
`AR` (diperiksa langsung). Jadi laju `ID` yang rendah bukan artefak gate.

### G.14.3 Laju terukur vs asumsi lama

| Bahasa | v3.2 (1.500 baris) | v3.3 (10.000 baris) | Selang 95% | Arah |
| :--- | ---: | ---: | :--- | :--- |
| `EN` | `0,400%` | `0,301%` | `0,23–0,38%` | 1,3× terlalu optimistis |
| `AR` | `2,530%` | `1,614%` | `1,41–1,85%` | 1,6× terlalu optimistis |
| `KO` | `2,267%` | `0,951%` | `0,79–1,14%` | 2,4× terlalu optimistis |
| `JA` | `0,200%` | `0,386%` | `0,28–0,51%` | **1,9× terlalu pesimistis** |
| `ZH` | `0,133%` | `0,150%` | `0,09–0,25%` | dekat |
| `ID` | `1,533%` | `0,318%` | `0,23–0,45%` | **4,8× terlalu optimistis** |

`ID` adalah kesalahan terbesar, dan itu menjelaskan §G.13.6: `hf_filter_id`
hanya mendapat `510` dokumen bukan karena bug, tetapi karena pasokan
berbahasa Indonesia yang benar-benar menyebut insiden/teknik ofensif memang
langka.

### G.14.4 Ukuran korpus yang sebenarnya (`/info`, `partial=False`)

| Config | Baris | `num_bytes` | Baris rata-rata | Byte/token |
| :--- | ---: | ---: | ---: | ---: |
| `zho_Hans` | `1.246.525.955` | `6,48 TB` | `5.060` B | `2,57` |
| `jpn_Jpan` (HPLT) | `417.708.183` | `2,49 TB` | `5.720` B | `3,66` |
| `jpn_Jpan` (fineweb-2) | `400.138.563` | `1,71 TB` | `4.317` B | `3,82` |
| `ind_Latn` (HPLT) | `98.141.856` | `0,41 TB` | `3.893` B | `4,03` |
| `ara_Arab` (HPLT) | `82.670.005` | `0,52 TB` | `6.109` B | `3,19` |
| `kor_Hang` (HPLT) | `38.866.835` | `0,21 TB` | `5.348` B | `3,29` |
| `fineweb CC-MAIN-2024-10` | `275.924.241` | `1,04 TB` | `3.568` B | `4,00` |

**Koreksi §G.13.1:** `jpn_Jpan` adalah `2,49 TB` bukan `1.339 GB`, dan
`zho_Hans` `6,48 TB` bukan `4.307 GB`.

**Koreksi §G.13.6:** "hasil `/filter` rata-rata `8.138` token/dokumen" adalah
**bias selection**, bukan sifat dokumen web. Dokumen acak hanya `892`–`1.969`
token. Ini justru memperkuat keputusan `D1 = Opsi B`: dokumen hasil harvest
normal mayoritas `≤ 4K` dan memang masuk `p0` secara alami.

### G.14.5 Apakah pasokan cukup? — **tidak untuk semua bahasa**

Pasokan keamanan = `laju × token mentah` per bahasa, dijumlahkan atas korpus
yang diukur. `Kekurangan` = Tabel G kolom Kekurangan (sudah termasuk headroom
`1,30×`).

| Bahasa | Korpus | Mentah | Keamanan | Batas bawah | Kekurangan | Margin | Cukup? |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `EN` | `2` | `525,3B` | `1,58B` | `1,11B` | `1,16B` | `1,37×` | ⚠️ |
| `AR` | `2` | `257,7B` | `4,16B` | `3,57B` | `2,25B` | `1,85×` | ✅ |
| `KO` | `2` | `132,5B` | `1,26B` | `1,04B` | `2,23B` | **`0,57×`** | ❌ |
| `JA` | `2` | `1.104,9B` | `4,26B` | `3,12B` | `2,28B` | `1,87×` | ✅ |
| `ZH` | `1` | `2.454,2B` | `3,68B` | `2,23B` | `1,19B` | `3,09×` | ✅ |
| `ID` | `2` | `182,3B` | `0,58B` | `0,41B` | `1,20B` | **`0,49×`** | ❌ |
| **TOTAL** | `11` | — | **`15,54B`** | **`11,48B`** | **`10,30B`** | **`1,51×`** | ✅ |

### G.14.6 Kesimpulan yang mengikat

1. **`JA` bukan lagi masalah.** Perkiraan lama `1.139B` token mentah untuk `JA`
   turun ke `591B`; dengan dua korpus `JA` mencapai margin `1,87×`. Ini
   membalik §G.11.4 yang menyebut `JA`/`ZH` sebagai pos terberat.
2. **`ZH` paling aman** (`3,09×`), dan cukup dari HPLT saja.
3. **`KO` (`0,57×`) dan `ID` (`0,49×`) tidak bisa ditutup** dari HPLT-2 +
   fineweb-2. Kekurangannya dalam token mentah: `KO` `±101B`, `ID` `±194B`.
4. **Totalnya lulus** (`1,51×`), jadi `14,20B` **feasible sebagai total** —
   yang tidak feasible adalah **pecahan bahasa tetap** di `5D_PLAN.md:138`.

Konsekuensi `4` adalah keputusan pemilik plan, bukan keputusan teknis:

| Opsi | Isi | Biaya |
| :--- | :--- | :--- |
| **G-1** pertahankan pecahan | gate per bahasa selamanya tertutup untuk `KO`/`ID` | `14,20B` tak tercapai |
| **G-2** alihkan kuota bahasa | potong `KO`→`±1,7B`, `ID`→`±1,2B`, tambahkan ke `AR`/`JA`/`ZH`/`EN`; total tetap `14,20B` | **`5D_PLAN.md:138` harus diubah** |
| **G-3** korpus ketiga untuk `KO`/`ID` | `CulturaX`, `OSCAR`, `CC-MAIN` bertahap | `HPLT` & `fineweb-2` sama-sama turunan `Common Crawl` → tumpang tindih besar, dedup Bloom akan membuangnya; hasil tidak pasti |

Rekomendasi: **G-2**, karena satu-satunya yang menjaga total `14,20B` dan
berdiri di atas pengukuran. `G-3` boleh dicoba lebih dulu untuk `KO` (defisit
`101B` lebih kecil), tetapi jangan dijadikan asumsi.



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

## CHECKLIST IMPLEMENTASI v3.2

**Fase 0 — Fondasi (blocker)**
- [x] Buat `scripts/fetch_hacking_offensive_security_2026.py` — `--selftest` **7/7** adapter
- [x] Buat `scripts/curate_hacking_corpus.py` — `--selftest` **6/6**
- [x] Buat `scripts/tokenize_hacking_corpus.py` — `--selftest` **11/11** (BPE asli)
- [x] Buat `scripts/compress_hacking_corpus.py` — `--selftest` **7/7** (Zstd-15 + sha1)
- [x] Buat `scripts/audit_hacking_formats.py --strict` (gate ekstensi + V4)
- [x] Perluas ekstensi `convert_hacking_raw_to_supported.py` (lihat `HACKING_PLAN_FETCH.md` §8)
- [x] Audit `est_tokens` → `scripts/audit_registry_estimates.py` (**5/5** selftest) — §G.8
- [x] Ukur repo GitHub nyata → `estimate_hacking_source_yield.py --measure` (62 repo, `0.552B` terukur)
- [x] Ukur laju filter crawl → `measure_hacking_adjacency_yield.py` (**6/6**, 3 shard)
- [x] Ukur hasil sitemap → `estimate_crawl_yield.py` (**5/5**)
- [x] **Pertahankan target `14.20B`** (batal turun ke `6.006B`) — `--demand` di `rebalance_hacking_budget.py` (**17/17** selftest), `--verify` selaras (§G.11.1)
- [x] Nyatakan **kekurangan pasokan `10.305B`** secara eksplisit + gate training (§G.11.3, §G.11.5)

**Fase 1 — `KO` + `ID` (target v3.2: `KO 2.440M` / `ID 1.720M`)**
- [ ] Fetch `KO`: boannews, dailysecu, boho.or.kr, ASEC AhnLab, KISA/KRCERT, ITWorld, Byline, ESTsecurity, tech.kakao/D2/Toss (tier-2)
- [ ] Fetch `ID`: BSSN, CISSReC, Xynexis, detik/antaranews tekno, repo thesis PT, ID Wikipedia
- [ ] Audit: `KO` dan `ID` mencapai plafon kolom v3.2 (gate skrip `≥25%` Hangul / stopword ID)
- [ ] **Kekurangan `KO +2.227M` / `ID +1.199M`** — butuh `234B` / `377B` token mentah dipindai (Tabel G v3.3). **`KO`/`ID` tidak tercover** oleh HPLT-2 + fineweb-2; lihat §G.14.6.

**Fase 2 — Long-context (`p2`–`p7` v3.2 = `3.710B`)**
- [x] Fetch NIST SP 800-86/61r3/83r1 + RFC set — **terukur `1.202.247` BPE / `22` dok** (§G.12.1)
- [x] Fetch `arxiv_forensics` (sumber baru, `subdomain=forensics`) — **satu-satunya yang mengisi `p6`**, `5/22` dok jatuh ke `p6` (§G.12.4)
- [ ] Fetch arXiv `cs.CR` (`arxiv_cscr`, `44M` est) — belum dijalankan
- [ ] ❌ IACR ePrint full-text — **PDF diblok Cloudflare `403`**; hanya *abstract-only* (§G.12.1)
- [ ] ❌ J-STAGE full-text — tidak merespons; hanya beranda (§G.12.1)
- [x] **Buat + jalankan `pack_repos_topo_128k.py --registry hacking`** — 62 repo, `44.754` dokumen, `987.14M` token BPE, `p2`-`p7` `0%` → `26,31%` basis v3.2 (`62,19%` basis v3.1), `p2` penuh, `0` dokumen dibuang (§G.10, §G.11.3)
- [x] **Jadwal jendela campuran** `16K`/`32K`/`64K`/`128K` proporsional anggaran fase (`--schedule proportional`, default) — `p2` `0,09%` → `100%`, pemotongan paksa `2.859` → `5` (§G.10)
- [ ] **Tutup sisa `2.734B` token `p2`-`p7` dari sumber non-repo** — NIST/RFC/arXiv/blog vendor; `p6` `4,07%` dan `p5` `22,69%` tidak bisa dinaikkan dengan packing (§G.10.4, §G.11.4)

**Fase 3 — Seimbangkan sub-cabang (Tabel B v3.2)**
- [ ] Kejar `crypto` (`1.200M`) dan `botnet` (`900M`) — dua baris dengan pasokan paling tipis
- [ ] Rebalance `web` (`1.700M`) dan pindahkan `AR` dari `web` ke `social`/`crypto`/`forensics`

**Fase 4 — Bahasa akademik (target v3.2: `EN 2.360M`, `JA 2.330M`, `ZH 2.160M`, `AR 3.190M`)**
- [ ] Qiita/Zenn/はてな (JA), 安全客/先知/看雪/腾讯/奇安信 (ZH)
- [ ] `AR` tier-2: ar.wikipedia + OWASP-AR + thesis OA + long-tail residual
- [ ] **`ZH` pos terberat** (`795B` token mentah), `JA` turun ke `591B`; **`KO`/`ID` butuh korpus ketiga** (§G.14.6)

**Fase 5 — Kurasi & verifikasi**
- [ ] Bloom 64-bit dedup, V4 7-layer, per-doc language gate
- [ ] Whitelist lisensi manual untuk setiap dataset HF (`gated:false` ≠ boleh latih)
- [ ] Holdout `2,368` probe + `blake2b` blocklist
- [x] **Stage 5 dijalankan** via `datasets-server /filter` (adapter baru `hf_filter`) — `22.678` dok / **`184,56M`** token, presisi `~75%` (§G.13.6)
- [x] Ukur ukuran nyata HPLT-2 (`size` API): `KO 121 GB`, `ID 228 GB`, `JA 1.339 GB`, `ZH 4.307 GB` (§G.13.1)
- [x] Perbaiki gate Tier-2: `hf_filter` semula lolos tanpa gate; kini wajib `STRONG_KW` (§G.13.4)
- [x] Perbaiki hang streaming `datasets` (`Got disconnected... Retrying [1/20]`) → `/filter`, `~41x` lebih cepat (§G.13.2)
- [ ] **Unduh massal HPLT-2** (`~6 TB`) — satu-satunya jalan menutup `10,15B` sisa (§G.13.8)
- [x] `AR` justru **tertinggi** (`128,63M` setelah 2 putaran) — plafon `/filter`-nya `~128,6M` (§G.13.6)
- [ ] `JA`/`ZH` berhenti di `1.462` dok — penyebab (jendela scan vs rate-limit) **belum terverifikasi** (§G.13.7)
- [ ] **Putuskan komposisi `core : adjacency`** — sekarang `4.7% : 95.3%` (§G.8.5)

**Fase 6 — Packing & training**
- [ ] **GATE:** jangan mulai training sebelum `pool >= 18.460B` (§G.11.5)
- [ ] Tokenize `bpe_v10.bin`, pack `4K → 8K → 16K → 32K → 64K → 128K → 16K → 128K`
- [ ] 3-Stage Domain Shifting v3.2: `p0 9.200B` / `p1–p5 4.000B` / `p6–p7 1.000B`
- [ ] Zstd-15, blok `1M` token, target `≤ 12.11 GB` (prosa `0.853`; kode/wordlist `0.482` byte/token → `6,84 GB` pada `14,20B`, lihat §G.10.3)
- [ ] Evaluasi transfer `30` arah + laporan `95% CI`

---

**Total:** `14.20B` token (`5.46%` dari `260B`) · **Pool terukur:** `8.155B` (`1.741×` epoch ⛔) · **Pool/epoch:** `0.574×` ⛔ · **Kekurangan:** `10.305B` (§G.11.3) · **Disk:** `6,84`-`12,11 GB` (Zstd-15)
**Status:** v3.2 (`2026-12-31`) — target `14.20B` dipertahankan sesuai `5D_PLAN.md`; Domain #13 **belum boleh training** sampai pool `>= 18.460B`. Sisa keputusan pemilik plan ada di §G.8.5 (komposisi `core : adjacency`) dan §G.11.4 (prioritas sweep bahasa).
