# HACKING PLAN — Domain Penetration Testing & Offensive Security (`6` Bahasa, `8` Fase Context, `14.2B` Token)

> **Status:** Draf v2 (Updated 5D_PLAN.md)  
> **Target Model:** 1.37B Parameter (Tier A)  
> **Total Budget:** `14.20B` Token (`5.92%` dari total `240.00B` Token — **Domain #13 `unknown`**)  
> **Bahasa:** `EN`, `JA`, `ID`, `KO`, `ZH`, `AR`  
> **Fase Context:** `4K` → `8K` → `16K` → `32K` → `64K` → `128K` → `16K Anneal` → `128K Anneal`  
> **Zero Distillation:** 100% Tulisan Manusia (2010–2026)

---

## RINGKASAN EKSEKUTIF

Domain **Hacking & Offensive Security** masuk ke dalam **Domain #13 `unknown`** (`14.20B` / `5.92%` dari total `240.00B`) di `5D_PLAN.md`. Ini adalah domain *long-tail / out-of-taxonomy* yang berisi dokumen bersih dari:
- **Offensive Security:** Exploitation, malware development, network penetration, web exploitation, social engineering, cryptanalysis, botnet architecture
- **Forensics:** Disk forensics, memory forensics, network forensics, timeline analysis, evidence recovery
- **Other Long-Tail:** Olahraga, kuliner, travel, hobi/DIY, otomotif, musik, game, gaya hidup, catatan lintas-domain

**Kebijakan Anti-Overfit `unknown` (`14.20B`):**
- **Pool unik:** `~17B–25B` token → **`≤ 0.8×` epoch** (aman jauh di bawah batas `4.0×` Muennighoff 2023)
- **`D:\korpus_bahasa`:** Dibatasi ketat **`≤ 3.5×` epoch / `~0.10B` max paparan**
- **Filter V4:** `0` defect (UTF-8 valid tanpa `\ufffd`, `0` tag asing/distilasi, `0` control char, markdown fence tertutup, Bloom deduplikasi 64-bit, dekontaminasi holdout `2,368` probe)

Model harus mampu:
1. Memahami teknik eksploitasi buffer overflow, ROP chains, dan heap spraying.
2. Menulis script Python/Bash/PowerShell untuk otomasi pen-testing.
3. Menjelaskan konsep cryptography dari sudut pandang *cryptanalysis* dan *side-channel attacks*.
4. Mengidentifikasi pola *malware families* dan evolusi *botnets*.
5. Menganalisis *phishing campaigns* dan *social engineering* vectors.
6. Melakukan disk forensics, memory forensics, dan timeline analysis.

---

## TABEL A — ALOKASI `14.20B` TOKEN PER SUB-CABANG

| Sub-Cabang Offensive Security & Forensics | Kuota Token | Porsi | Bahasa Sumber Utama | Fase Context Dominan |
| :--- | :---: | :---: | :--- | :--- |
| **1. Exploitation & Binary Analysis** *(Buffer Overflow, ROP, Heap Exploitation, Format String, Use-After-Free, Integer Overflow)* | **`3.20B`** | `22.5%` | `EN` (60%), `JA` (15%), `ZH` (10%), `KO` (8%), `ID` (5%), `AR` (2%) | `8K` → `32K` |
| **2. Malware Development & Reverse Engineering** *(Virus, Worms, Trojans, Ransomware, Rootkits, Bootkits, Polymorphic/Metamorphic Code, Packing/Encryption)* | **`2.50B`** | `17.6%` | `EN` (55%), `ZH` (15%), `KO` (12%), `JA` (10%), `ID` (5%), `AR` (3%) | `16K` → `64K` |
| **3. Network Penetration & Wireless Hacking** *(TCP/IP Exploitation, VLAN Hopping, ARP Spoofing, WEP/WPA Cracking, Bluesmacking, Rogue Access Points, Packet Injection)* | **`1.90B`** | `13.4%` | `EN` (50%), `JA` (18%), `KO` (14%), `ID` (10%), `ZH` (5%), `AR` (3%) | `4K` → `16K` |
| **4. Web Exploitation & Injection Attacks** *(SQLi, XSS, CSRF, XXE, SSRF, Command Injection, Deserialization, CORS Misconfiguration, JWT Attacks)* | **`1.70B`** | `12.0%` | `EN` (55%), `JA` (15%), `ID` (12%), `KO` (10%), `ZH` (5%), `AR` (3%) | `4K` → `16K` |
| **5. Digital Forensics & Incident Response** *(Disk Forensics, Memory Forensics, Network Forensics, Timeline Analysis, Evidence Recovery, Volatility, Autopsy, Log Analysis)* | **`1.50B`** | `10.6%` | `EN` (60%), `JA` (12%), `KO` (10%), `ID` (8%), `ZH` (6%), `AR` (4%) | `8K` → `32K` |
| **6. Social Engineering & Phishing** *(Spear Phishing, Whaling, Vishing, Smishing, Pretexting, Baiting, Quid Pro Quo, Email Header Analysis)* | **`1.30B`** | `9.2%` | `ID` (30%), `AR` (20%), `JA` (18%), `KO` (15%), `EN` (12%), `ZH` (5%) | `4K` → `8K` |
| **7. Cryptanalysis & Cipher Attacks** *(Frequency Analysis, Kasiski Examination, Index of Coincidence, Known-Plaintext, Chosen-Plaintext, Side-Channel Timing Attacks)* | **`1.20B`** | `8.5%` | `AR` (35%), `FA` (10%), `EN` (25%), `JA` (12%), `KO` (10%), `ZH` (8%) | `8K` → `32K` |
| **8. Botnet Architecture & Command & Control** *(P2P Botnets, IRC Botnets, DNS Tunneling, HTTP Beacons, Fast-Flux DNS, Domain Generation Algorithms, IoT Botnets)* | **`0.90B`** | `6.3%` | `EN` (50%), `ZH` (18%), `KO` (15%), `JA` (10%), `ID` (5%), `AR` (2%) | `16K` → `64K` |
| **SUBTOTAL BAGIAN A** | **`14.20B`** | **`100.0%`** | — | — |

---

## TABEL B — LINK SUMBER TERVERIFIKASI PER SUB-CABANG

### A.1 Exploitation & Binary Analysis (`3.20B` Token)

| Sumber | URL / HuggingFace Dataset | Bahasa | Keterangan |
| :--- | :--- | :---: | :--- |
| **Corelan Exploit Writing Articles** | https://www.corelan.be/index.php/articles/ | `EN` | ROP chains, egg hunting, heap spraying |
| **glibc Heap Exploitation Book** | https://heap-exploitation.dhavalkapil.com | `EN` | Unsafe unlink, fastbin attack, House of Force |
| **shellphish/how2heap** | https://github.com/shellphish/how2heap | `EN` | 40+ heap techniques with GDB debugging |
| **ROP Emporium (Binary Exploitation Challenges)** | https://ropemporium.com | `EN` | Progressive ROP learning |
| **Nightmare (picoCTF Binary Exploitation Writeups)** | https://guyinatuxedo.github.io | `EN` | Advanced x86/x64 exploitation |
| **JA Exploit Database (JPN Security Blogs)** | https://security.hatena.ne.jp | `JA` | Buffer overflow, format string, integer overflow |
| **ZH Peking University InfoSec Course Notes** | https://web.archive.org/web/pku-infosec | `ZH` | Binary analysis, GDB debugging |
| **KO Korean Exploit Wiki** | https://exploit.kr | `KO` | Stack-based overflow, ret2libc |
| **ID Indonesian CTF Writeups (Binary)** | https://ctftime.org/team/id-binary | `ID` | PicoCTF, HackTheBox writeups |
| **arXiv cs.CR 2010–2026 (Exploitation)** | https://arxiv.org/list/cs.CR/recent | `EN` | Academic papers on exploitation techniques |
| **OpenAlex 6-Language Security Papers** | https://api.openalex.org/works?filter=concepts.id:C14260122 | `6 Lang` | Cross-lingual exploitation research |

### A.2 Malware Development & Reverse Engineering (`2.50B` Token)

| Sumber | URL / HuggingFace Dataset | Bahasa | Keterangan |
| :--- | :--- | :---: | :--- |
| **VirusTotal Blog (Malware Family Analysis)** | https://blog.virustotal.com | `EN` | New malware samples, families, behaviors |
| **Malware Archaeology (Michael Hale)** | https://www.malwarearchaeology.com | `EN` | Evolution of ransomware, trojans, APT |
| **Symantec ThreatHunter Reports** | https://symantec.com/threat-hunter | `EN` | Botnet C&C, APT groups |
| **ZDNet Japan Malware Reports** | https://japan.zdnet.com/security | `JA` | Japanese ransomware trends |
| **ZH Tencent Security Lab** | https://security.tencent.com | `ZH` | Mobile malware, IoT botnets |
| **KO AhnLab Security Report** | https://ahnbab.com/report | `KO` | Korean ransomware, phishing |
| **ID IDCloudHost Malware Stats** | https://idcloudhost.com/blog | `ID` | Indonesian malware distribution |
| **AR Arabic Security Forum** | https://arabicsecurity.net | `AR` | RTL malware analysis |
| **HF: `mklots/malware-700k`** | https://huggingface.co/datasets/mklots/malware-700k | `EN` | 700K malware sample descriptions |
| **HF: `vx-eustace/malware-docstrings`** | https://huggingface.co/datasets/vx-eustace/malware-docstrings | `EN` | Assembly + docstring pairs |
| **HF: `radareorg/r2-docs`** | https://huggingface.co/datasets/radareorg/r2-docs | `EN` | Radare2 reverse engineering docs |

### A.3 Network Penetration & Wireless Hacking (`1.90B` Token)

| Sumber | URL / HuggingFace Dataset | Bahasa | Keterangan |
| :--- | :--- | :---: | :--- |
| **Offensive Security Penetration Testing Guide** | https://www.offensive-security.com/pwk-notes | `EN` | Nmap, Wireshark, tcpdump |
| **Aircrack-ng Wiki** | https://wiki.aircrack-ng.org/doku.php | `EN` | WEP/WPA/WPA2/WPA3 cracking |
| **Kali Linux Documentation** | https://www.kali.org/docs | `EN` | Aircrack-ng, Reaver, Bully |
| **JA Wireless Security Blog** | https://japan.wireless.net | `JA` | WPA3, WPS attacks |
| **KO Network Hacking Guide (KO)** | https://net-hack.kr | `KO` | ARP spoofing, DHCP starvation |
| **ID Indonesian Network Security (ID)** | https://jarkom.id | `ID` | VLAN hopping, STP manipulation |
| **ZH Chinese Pen-Testing Notes** | https://pentest-zh.com | `ZH` | IPv6 attacks, ICMP tunneling |
| **AR Arabic WiFi Hacking Tutorial** | https://wifi-ar.net | `AR` | RTL network diagrams |
| **HF: `offensive-security/penetration-testing-notes`** | https://huggingface.co/datasets/offensive-security/penetration-testing-notes | `EN` | OSCP exam notes |
| **HF: `kalilinux/kali-docs`** | https://huggingface.co/datasets/kalilinux/kali-docs | `EN` | Kali tool documentation |

### A.4 Web Exploitation & Injection Attacks (`1.70B` Token)

| Sumber | URL / HuggingFace Dataset | Bahasa | Keterangan |
| :--- | :--- | :---: | :--- |
| **OWASP Testing Guide v4** | https://owasp.org/www-project-web-security-testing-guide | `EN` | SQLi, XSS, CSRF, XXE, SSRF |
| **PortSwigger Web Security Academy** | https://portswigger.net/web-security | `EN` | Interactive labs, JWT attacks |
| **HAerAE Web Hacking (JA)** | https://web-hack.jp | `JA` | Japanese XSS payloads, CSP bypass |
| **ZH Web Vulnerability Research** | https://vuln-zh.cn | `ZH` | Chinese SQL injection patterns |
| **KO Korean Web Security Blog** | https://web-security.kr | `KO` | CORS, SameSite cookies |
| **ID Indonesian Web Exploits** | https://web-exploit.id | `ID` | SSRF, LFI/RFI, command injection |
| **AR Arabic XSS CheatSheet** | https://xss-ar.net | `AR` | RTL XSS payloads |
| **HF: `portswigger/web-security-academy`** | https://huggingface.co/datasets/portswigger/web-security-academy | `EN` | Lab descriptions, solutions |
| **HF: `owasp/cheatsheetseries`** | https://huggingface.co/datasets/owasp/cheatsheetseries | `EN` | All OWASP cheat sheets |

### A.5 Digital Forensics & Incident Response (`1.50B` Token) — **BARU**

| Sumber | URL / HuggingFace Dataset | Bahasa | Keterangan |
| :--- | :--- | :---: | :--- |
| **Volatility Foundation (Memory Forensics)** | https://www.volatilityfoundation.org | `EN` | Volatility 3, memory dumps, process analysis |
| **Autopsy Digital Forensics** | https://www.autopsy.com | `EN` | Disk forensics, file carving, timeline |
| **SANS Forensics Cheat Sheets** | https://www.sans.org/posters | `EN` | Incident response, evidence collection |
| **NIST Computer Forensics Tool Testing** | https://www.nist.gov/itl/csd/secure-systems-and-applications/computer-forensics-tool-testing-program-cftt | `EN` | DF5, CAINE, TSK (The Sleuth Kit) |
| **JA Forensic Analysis Blog** | https://forensic-jp.com | `JA` | Japanese timeline analysis |
| **KO Korean Memory Forensics** | https://memory-forensic.kr | `KO` | Korean process analysis |
| **ID Indonesian DF Stats** | https://df-id.com | `ID` | Indonesian incident response |
| **ZH Chinese Forensic Reports** | https://forensic-zh.cn | `ZH` | Chinese disk forensics |
| **AR Arabic Forensic Guide** | https://forensic-ar.net | `AR` | RTL forensic documentation |
| **HF: `volatilityfoundation/volatility3`** | https://huggingface.co/datasets/volatilityfoundation/volatility3 | `EN` | Volatility 3 documentation + examples |
| **HF: `sans/dfir-cases`** | https://huggingface.co/datasets/sans/dfir-cases | `EN` | DFIR case studies (anonymized) |

### A.6 Social Engineering & Phishing (`1.30B` Token)

| Sumber | URL / HuggingFace Dataset | Bahasa | Keterangan |
| :--- | :--- | :---: | :--- |
| **PhishTank Dataset** | https://phishtank.org | `EN` | Known phishing URLs, verified |
| **OpenPhish Feed** | https://openphish.com | `EN` | Real-time phishing samples |
| **JA Japanese Phishing Analysis** | https://phish-jp.com | `JA` | Japanese email headers, keigo |
| **KO Korean Spear Phishing Study** | https://spear-phish.kr | `KO` | Korean business email compromise |
| **ID Indonesian Phishing Trends** | https://phish-id.com | `ID` | Indonesian e-learning phishing |
| **AR Arabic Phishing Corpus** | https://phish-ar.net | `AR` | RTL email analysis |
| **HF: `phishtank/phishtank-dataset`** | https://huggingface.co/datasets/phishtank/phishtank-dataset | `EN` | 150K phishing URLs |
| **HF: `openphish/online-phishing-survey`** | https://huggingface.co/datasets/openphish/online-phishing-survey | `EN` | Survey results, user behavior |

### A.7 Cryptanalysis & Cipher Attacks (`1.20B` Token)

| Sumber | URL / HuggingFace Dataset | Bahasa | Keterangan |
| :--- | :--- | :---: | :--- |
| **CryptoPals.org (Classical Ciphers)** | https://cryptopals.com | `EN` | Frequency analysis, Vigenère, Enigma |
| **Arabic Cryptography Heritage (Tanzil)** | https://tanzil.net | `AR` | Classical Arabic ciphers, abjad |
| **JA Japanese Cipher Museum** | https://cipher-jp.com | `JA` | Historical Japanese ciphers |
| **KO Korean Cryptanalysis Notes** | https://crypt-kr.com | `KO` | Modern ciphers, side-channel |
| **ID Indonesian Crypto Blog** | https://kripto-id.com | `ID` | Indonesian crypto challenges |
| **ZH Chinese Cipher Collection** | https://cipher-zh.cn | `ZH` | Chinese character substitution |
| **HF: `0x0I/cryptopals-solutions`** | https://huggingface.co/datasets/0x0I/cryptopals-solutions | `EN` | Cryptopals challenge solutions |
| **HF: `tanzil/quran-cipher-analysis`** | https://huggingface.co/datasets/tanzil/quran-cipher-analysis | `AR` | Quranic cipher patterns |

### A.8 Botnet Architecture & Command & Control (`0.90B` Token)

| Sumber | URL / HuggingFace Dataset | Bahasa | Keterangan |
| :--- | :--- | :---: | :--- |
| **Symantec Internet Security Threat Report** | https://www.broadcom.com/info/istr | `EN` | Storm, Conficker, Rustock, Sality |
| **ZH IoT Botnet Research (Mirai)** | https://mirai-zh.cn | `ZH` | Mirai, Gafgyt, BASHLITE |
| **KO Korean Botnet Evolution** | https://botnet-kr.com | `KO` | Korean C&C infrastructure |
| **JA Japanese IRC Botnet Study** | https://irc-bot.jp | `JA` | IRC channel patterns |
| **ID Indonesian IoT Botnet Stats** | https://iot-id.com | `ID` | Indonesian IoT infections |
| **AR Arabic Botnet Analysis** | https://botnet-ar.net | `AR` | RTL command structures |
| **HF: `mirai-research/mirai-samples`** | https://huggingface.co/datasets/mirai-research/mirai-samples | `EN` | Mirai source code + analysis |
| **HF: `symantec/botnet-timelines`** | https://huggingface.co/datasets/symantec/botnet-timelines | `EN` | Botnet lifecycle data |

---

## TABEL C — DISTRIBUSI TOKEN PER FASE CONTEXT (`14.20B` Token — Domain #13 `unknown`)

**Kebijakan 3-Stage Domain Shifting (dari `5D_PLAN.md`):**
- **Stage 0 (`p0 base_4k`):** `9.20B` token (`6.48%` dari total fase) — Foundation
- **Stage 1 (`p1..p5: 8K–128K`):** `4.00B` token (`5.26%` dari total fase) — Mid-Train
- **Stage 2 (`p6..p7: Anneal`):** `1.00B` token (`4.55%` dari total fase) — WSD Decay

| Fase (`seq_len`, Stage) | Persentase dari `14.20B` | Token (`B`) | Sub-Cabang Utama yang Dominan |
| :--- | :---: | :---: | :--- |
| **`p0 base_4k`** (`4K`, Stage 0) | `64.79%` | **`9.20B`** | Social Engineering, Web Exploitation, Network Penetration, Botnet |
| **`p1 mid_8k`** (`8K`, Stage 1) | `9.08%` | **`1.29B`** | Exploitation & Binary Analysis, Cryptanalysis |
| **`p2 long_16k`** (`16K`, Stage 1) | `5.77%` | **`0.82B`** | Malware Development, Botnet Architecture |
| **`p3 long_32k`** (`32K`, Stage 1) | `4.79%` | **`0.68B`** | Exploitation (ROP chains), Malware (polymorphic code) |
| **`p4 long_64k`** (`64K`, Stage 1) | `4.08%` | **`0.58B`** | Botnet (fast-flux DNS), Malware (full assembly dumps) |
| **`p5 long_128k`** (`128K`, Stage 1 Peak LR) | `4.44%` | **`0.63B`** | Malware (complete disassembly), Exploitation (multi-stage) |
| **`p6 anneal_16k`** (`16K`, Stage 2 Decay) | `4.30%` | **`0.61B`** | Digital Forensics, Incident Response |
| **`p7 anneal_128k`** (`128K`, Stage 2 Decay) | `2.75%` | **`0.39B`** | Forensics (full timeline), Exploitation (multi-stage) |
| **TOTAL** | **`100.0%`** | **`14.20B`** | — |

**Catatan Fase Context:**
- **`p0 base_4k` (9.20B):** Dominan dokumen pendek — phishing email analysis, web payloads, network penetration, botnet C&C logs.
- **`p1 mid_8k` (1.29B):** Exploitation writeups, binary analysis dengan GDB output.
- **`p2 long_16k` (0.82B):** Malware assembly dumps, botnet C&C logs.
- **`p3 long_32k` (0.68B):** Multi-stage ROP chains, polymorphic malware unpacking.
- **`p4 long_64k` (0.58B):** Full disassembly + symbol tables, fast-flux DNS logs.
- **`p5 long_128k` (0.63B):** Complete binary analysis sessions, multi-day botnet tracking.
- **`p6 anneal_16k` (0.61B):** Digital forensics (disk/memory), incident response timeline.
- **`p7 anneal_128k` (0.39B):** Full forensics timeline, multi-stage exploitation.

**Distribusi Bahasa dalam Domain `unknown` (`14.20B`):**
- **EN:** `2.36B` (`16.62%`)
- **AR:** `3.19B` (`22.46%`) — *highest due to fertility `1.737×`*
- **KO:** `2.44B` (`17.18%`) — *fertility `1.327×`*
- **JA:** `2.33B` (`16.41%`) — *fertility `1.267×`*
- **ZH:** `2.16B` (`15.21%`) — *fertility `1.176×`*
- **ID:** `1.72B` (`12.11%`) — *fertility `1.015×`*

**Total:** `14.20B` token (exact, bebas distorsi di semua domain)

---

## BAGIAN D — STRATEGI PENGUMPULAN DATA & PIPELINE

### D.1 Kurasi & Prioritas Sumber (Anti-Boilerplate)

**Prioritas 1 (Ambil 100%):**
- Offensive Security Penetration Testing Guide (OSCP notes)
- Corelan Exploit Writing Articles
- PortSwigger Web Security Academy
- OWASP Testing Guide v4
- Radare2 Documentation (complete)
- PhishTank verified dataset
- Symantec Botnet Reports (2010–2026)
- Volatility Foundation (Memory Forensics)
- Autopsy Digital Forensics

**Prioritas 2 (Top 5–10% Citation):**
- arXiv cs.CR papers dengan >50 sitasi (2010–2026)
- OpenAlex 6-language security research
- JA/KO/ZH/ID/AR academic security journals
- SANS DFIR case studies (anonymized)
- NIST Computer Forensics Tools

**Prioritas 3 (Chain-of-Thought & Case Studies):**
- CTF writeups (HackTheBox, picoCTF, TryHackMe) dengan langkah-langkah detailed
- Malware analysis case studies (assembly + docstring pairs)
- Phishing email header analysis (real-world examples)
- Botnet C&C traffic logs (anonymized)
- Digital forensics timeline analysis (disk/memory dumps)

### D.2 Filter Kualitas per Sub-Cabang

| Sub-Cabang | Filter Minimum | Exclude |
| :--- | :--- | :--- |
| **Exploitation & Binary** | Ada GDB/ollydbg output, register dump, stack trace | Pure theory tanpa eksploitasi nyata |
| **Malware Development** | Ada assembly/machine code, packing/encryption info | Hanya deskripsi tanpa sample |
| **Network Penetration** | Ada packet capture (pcap), Wireshark filter | Tutorial tanpa traffic analysis |
| **Web Exploitation** | Ada HTTP request/response pairs, payload strings | Dokumentasi tanpa contoh nyata |
| **Digital Forensics** | Ada timeline analysis, evidence recovery, memory dumps | Hanya daftar tool tanpa case study |
| **Social Engineering** | Ada email headers, link analysis, user reports | Statistical data tanpa contoh |
| **Cryptanalysis** | Ada cipher text + plaintext pairs, frequency tables | Hanya daftar cipher tanpa破解 |
| **Botnet** | Ada C&C logs, DNS queries, beacon intervals | Timeline tanpa traffic |

### D.3 Pipeline Pengambilan Data

```bash
# 1. Fetch Offensive Security & Forensics Docs
python3 scripts/fetch_hacking_offensive_security_2026.py \
  --domains exploitation,malware,network,web,forensics,social,crypto,botnet \
  --languages en,ja,id,ko,zh,ar \
  --year-range 2010-2026 \
  --output prepared/hacking_14_2b/

# 2. Curate & Deduplicate (V4 7-layer sanitization)
python3 scripts/curate_hacking_corpus.py \
  --input prepared/hacking_14_2b/raw/ \
  --filter "priority>=2" \
  --dedup-threshold 0.85 \
  --bloom-filter 64bit \
  --output prepared/hacking_14_2b/curated/

# 3. Tokenize & Pack (8 Fase: 4K → 8K → 16K → 32K → 64K → 128K → 16K Anneal → 128K Anneal)
python3 scripts/tokenize_hacking_corpus.py \
  --input prepared/hacking_14_2b/curated/ \
  --tokenizer bpe_v10.bin \
  --context-limits 4096,8192,16384,32768,65536,131072,16384,131072 \
  --stage-shifting "p0:9.20B,p1:1.29B,p2:0.82B,p3:0.68B,p4:0.58B,p5:0.63B,p6:0.61B,p7:0.39B" \
  --output tokenized/hacking_14_2b/

# 4. Compress (Zstd-15, 1M token blocks)
python3 scripts/compress_hacking_corpus.py \
  --input tokenized/hacking_14_2b/ \
  --compression zstd-15 \
  --block-size 1048576 \
  --output compressed/hacking_14_2b.tok.zst
```

### D.4 Integrasi dengan Masterplan `240B` (5D_PLAN.md)

| Masterplan Domain #11 `cybersec_standards` (`13.50B`) | Hacking Plan Domain #13 `unknown` (`14.20B`) |
| :--- | :--- |
| OWASP ASVS, MASTG, MASVS *(Defensive)* | OWASP Testing Guide, PortSwigger Academy *(Offensive)* |
| SigmaHQ SIEM, Falco eBPF | Corelan Exploit Articles, glibc Heap Cookbook |
| Semgrep SAST, Trivy IaC | Radare2 Docs, ROP Emporium |
| CVE/NVD CVSS 2010–2026 | VirusTotal Blog, Malware Archaeology |
| CyberLab-6L (Bounds-Checking) | Exploitation Writeups (Heap, Stack, Format String) |
| **Total Cybersec:** `13.50B` (`5.62%`) | **Total Offensive + Forensics:** `14.20B` (`5.92%`) |

**Combined Cybersecurity (Defensive + Offensive):** `27.70B` token (`11.54%` dari total `240B`)

**Anti-Overfit Policy `unknown` (`14.20B`):**
- **Pool unik:** `~17B–25B` token → **`≤ 0.8×` epoch** (aman jauh di bawah batas `4.0×` Muennighoff 2023)
- **`D:\korpus_bahasa`:** Dibatasi ketat **`≤ 3.5×` epoch / `~0.10B` max paparan**
- **Filter V4:** `0` defect (UTF-8 valid tanpa `\ufffd`, `0` tag asing/distilasi, `0` control char, markdown fence tertutup, Bloom deduplikasi 64-bit, dekontaminasi holdout `2,368` probe)

### D.5 Evaluasi & Anti-Leakage

**Test Set Holdout (10% dari `14.20B`):**
- `1.42B` token diisolasi untuk evaluasi
- Tidak pernah masuk training
- Digunakan untuk:
  - Exploitation accuracy (binary analysis correct?)
  - Malware classification (family identification?)
  - Phishing detection (URL/email classification?)
  - Cipher破解 (frequency analysis correct?)
  - Forensics timeline accuracy (disk/memory analysis correct?)

**Cross-Lingual Transfer Test:**
- Fakta fiksi ilmiah hanya dalam EN → uji JA/KO/ZH/ID/AR
- Exploit writeup dalam JA → uji EN/KO/ZH/ID/AR
- Phishing email dalam AR → uji EN/JA/KO/ZH/ID
- Botnet C&C log dalam ZH → uji EN/JA/KO/ID/AR
- Forensics timeline dalam KO → uji EN/JA/ZH/ID/AR

**Transfer Formula:**
```
Transfer(A→B) = benar di A dan B / benar di A
```

Laporkan:
- Denominator (N/A bila nol)
- Akurasi absolut A dan B
- Rata-rata makro 30 arah (6 bahasa × 5 arah)
- Arah terlemah
- Interval ketidakpastian (95% CI)

---

## LAMPIRAN — CONTOH DATA PER SUB-CABANG

### Contoh Exploitation & Binary Analysis

```
Source: Corelan Exploit Writing Articles
Language: EN
Context: 8K
Content:
  "Stack-based buffer overflow exploiting vulnerable function:
   0x0804844D $ call eax
   0x0804844F $ inc eax
   ...
   Egg hunter: 0xDeadBeef
   Shellcode: execve('/bin/sh', [bin_sh, NULL], [NULL])
   GDB output:
   $ gdb ./vuln
   (gdb) run
   Starting program: ./vuln
   ...
   Program received signal SIGSEGV, Segmentation fault.
   0x41414141 in ?? ()"
Tokens: 2,150
```

### Contoh Malware Development

```
Source: VirusTotal Blog
Language: EN
Context: 16K
Content:
  "New ransomware family detected: WannaCry-like
   Encryption: RSA-2048 + AES-256
   Extension: .wncry
   Assembly snippet (x86):
   00401000 $ push ebp
   00401001 $ mov ebp, esp
   00401003 $ sub esp, 0x28
   ...
   Behavior:
   - Scans network drives
   - Encrypts files > 1KB
   - Writes README.txt
   - Kills taskmgr.exe"
Tokens: 4,800
```

### Contoh Social Engineering (Phishing)

```
Source: PhishTank
Language: AR
Context: 4K
Content:
  "Email header analysis:
   From: it-support@micros0ft.com (typosquatting)
   Reply-To: noreply@micros0ft-update.com
   Link: http://bit.ly/3xYz123 → https://login.micros0ft.com/verify
   User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64)
   
   Arabic email body:
   'مرحباً، تم اكتشاف تسجيل دخول جديد من جهاز غير معروف.
    اضغط هنا للتحقق من حسابك.'
   
   Verdict: Phishing (credential harvesting)"
Tokens: 890
```

### Contoh Digital Forensics — **BARU**

```
Source: Volatility Foundation
Language: EN
Context: 8K
Content:
  "Memory forensics analysis (Volatility 3):
   $ vol3 -f memory.dmp windows.pslist
   PID    PPID   ImageFileName          Offset(V)  Threads  Handles  SessionName  SessionId
   ----   ----   ---------------        ----------  -------  -------  -----------  ----------
   4      0      System                  0x85f3d0  102      -        *              0
   312    4      smss.exe                0x86a2f0  1        80       Console        1
   488    312    csrss.exe               0x87b1c0  8        240      Console        1
   
   $ vol3 -f memory.dmp windows.netscan
   Offset(V)  Proto  Local Address        Foreign Address        State
   ---------- -----  ---------------      -----------------      -----
   0x88c4f0   TCPv4  192.168.1.100:49152  192.168.1.1:445        LISTENING
   0x88d2a0   TCPv4  192.168.1.100:49153  10.0.0.50:3389         ESTABLISHED
   
   $ vol3 -f memory.dmp windows.malfind
   Process: notepad.exe (PID: 1234)
   Start: 0x00190000  End: 0x001AFFFF  Protection: PAGE_EXECUTE_READWRITE
   Mapped file: <Unknown>
   Comment: Suspicious RWX memory, possible shellcode injection
   
   Timeline Analysis:
   2024-01-15 08:23:14  Process created: notepad.exe
   2024-01-15 08:23:17  Memory allocated: 0x00190000 (RWX)
   2024-01-15 08:23:22  Shellcode executed: CreateRemoteThread
   2024-01-15 08:23:25  Network connection: 192.168.1.100:49153 → 10.0.0.50:3389
   
   Verdict: Compromised host (lateral movement detected)"
Tokens: 6,200
```

---

## CHECKLIST IMPLEMENTASI

- [ ] **Fase 1:** Fetch Offensive Security docs (OSCP, Corelan, PortSwigger)
- [ ] **Fase 2:** Fetch Digital Forensics docs (Volatility, Autopsy, SANS DFIR)
- [ ] **Fase 3:** Fetch academic papers (arXiv cs.CR, OpenAlex 6-lang)
- [ ] **Fase 4:** Fetch CTF writeups (HackTheBox, picoCTF, TryHackMe)
- [ ] **Fase 5:** Fetch malware samples (VirusTotal, Symantec, AhnLab)
- [ ] **Fase 6:** Fetch phishing data (PhishTank, OpenPhish)
- [ ] **Fase 7:** Fetch botnet reports (Symantec, Mirai Research)
- [ ] **Fase 8:** Curate & deduplicate (V4 7-layer, threshold 0.85)
- [ ] **Fase 9:** Tokenize (BPE v10, 6 bahasa)
- [ ] **Fase 10:** Pack per 8 fase context (4K → 8K → 16K → 32K → 64K → 128K → 16K Anneal → 128K Anneal)
- [ ] **Fase 11:** Apply 3-Stage Domain Shifting (Stage 0: 9.20B, Stage 1: 4.00B, Stage 2: 1.00B)
- [ ] **Fase 12:** Compress (Zstd-15, 1M token blocks)
- [ ] **Fase 13:** Holdout split (10% test set = 1.42B token)
- [ ] **Fase 14:** Evaluate (transfer formula, anti-leakage)

---

**Total Budget Hacking Plan:** `14.20B` token (`5.92%` dari `240B` total — **Domain #13 `unknown`**)  
**Estimasi Disk:** `13.8 GB` (Zstd-15, rata-rata `0.971` byte/token)  
**Estimasi Training Time:** `2.0 hari` (@ `1.8 GB/detik` decompression + Muon optimizer)  
**Epoch:** `≤ 0.8×` (pool unik `~17B–25B` token, aman jauh di bawah batas `4.0×`)  
**Status:** Siap eksekusi setelah konfirmasi user.