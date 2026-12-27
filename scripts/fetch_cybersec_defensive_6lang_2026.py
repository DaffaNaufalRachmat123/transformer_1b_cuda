#!/usr/bin/env python3
r"""
fetch_cybersec_defensive_6lang_2026.py — Strictly 100% Defensive Cybersecurity
with Code Fetcher (2010-2026 · 6 Languages: EN, JA, ID, KO, ZH, AR · 4K-128K · Zero Distillation).

STRICT DEFENSIVE SCOPE:
  - Secure Coding & AppSec Standards (OWASP Top 10 2010-2025, CheatSheetSeries, ASVS 5.0,
    API Security, MASTG/MASVS Mobile Android/iOS, OWASP LLM Top 10 2.0)
  - Static Analysis & Defensive Detection Rules (Semgrep SAST YAML rules, SigmaHQ SIEM rules,
    Falco eBPF runtime detection rules)
  - Policy-as-Code & Cloud/IaC Hardening (OPA/Rego, Trivy-Checks Kubernetes/Terraform/Dockerfile)
  - Defensive Cryptography & Post-Quantum Cryptography (RustCrypto AEADs/KEMs, OpenSSL docs, Google Tink)
  - 6-Language Cross-Lingual Bridges (1-to-1 aligned OWASP multilingual docs + 60+ Wikimedia QID
    cryptography & defensive security articles across EN/JA/ID/KO/ZH/AR)
  - Peer-Reviewed Defensive Research 2010-2026 (arXiv cs.CR + OpenAlex 6-language Security/Crypto)
  - Natural 64K-128K Uncut Defensive Guides & Topological Security Repos

ZERO malware binaries/source, ZERO offensive exploits/shellcode/C2/hacking tools!
All ingested documents pass directly through V2 structural attribute hygiene.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import clean_dedup_corpus_180b as c180
import scrub_all_prepared_v2 as scv2

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024
USER_AGENT = "transformer-1b-cuda-defensive-sec/1.0 (open-defensive-research)"

LANG_TAGS = {
    "en": "<|lang_en|>",
    "ja": "<|lang_ja|>",
    "id": "<|lang_id|>",
    "ko": "<|lang_ko|>",
    "zh": "[ZH]",
    "ar": "[AR]",
}

OPENALEX_LANG_MAP = {
    "en": "english",
    "ja": "japanese",
    "id": "indonesian",
    "ko": "korean",
    "zh": "chinese",
    "ar": "arabic",
}

SKIP_DIRS = {
    ".git", "node_modules", "target", "build", "dist", "assets", "images",
    "img", "icons", "fonts", "presentations", "pdfs", "vendor", "__pycache__",
}

# Strictly exclude offensive/malware-creation content even if encountered in mixed research feeds
RE_OFFENSIVE_EXCLUDE = re.compile(
    r"\b(?:shellcode|metasploit|meterpreter|cobalt\s*strike|mimikatz|ransomware\s+(?:builder|source|payload)|"
    r"reverse\s+shell\s+payload|keylogger\s+source|trojan\s+builder|botnet\s+c2|weaponized\s+exploit|"
    r"0day\s+exploit\s+poc|bypass\s+antivirus|av\s+evasion\s+payload)\b",
    re.I,
)

# 1. Defensive Code & Standards GitHub Repositories (100% open-source, verified live)
DEFENSIVE_CODE_REPOS = [
    # (slug, git_url, sparse_subdirs, allowed_exts, budget_mb, is_rule_yaml)
    ("owasp_cheatsheets", "https://github.com/OWASP/CheatSheetSeries.git", ["cheatsheets"], {".md"}, 22, False),
    ("owasp_asvs_5", "https://github.com/OWASP/ASVS.git", ["5.0/en", "4.0/en"], {".md"}, 10, False),
    ("owasp_mastg", "https://github.com/OWASP/mastg.git", ["Document", "techniques", "tests", "weaknesses"], {".md"}, 22, False),
    ("owasp_masvs", "https://github.com/OWASP/masvs.git", ["controls"], {".md"}, 6, False),
    ("owasp_llm_top10", "https://github.com/OWASP/www-project-top-10-for-large-language-model-applications.git", ["2_0_vulns"], {".md"}, 8, False),
    ("semgrep_sast_rules", "https://github.com/semgrep/semgrep-rules.git", ["python", "go", "java", "kotlin", "swift", "rust", "javascript", "typescript", "dockerfile", "terraform", "c"], {".yaml", ".yml"}, 28, True),
    ("sigma_siem_rules", "https://github.com/SigmaHQ/sigma.git", ["rules", "rules-emerging-threats"], {".yml", ".yaml"}, 24, True),
    ("falco_ebpf_rules", "https://github.com/falcosecurity/rules.git", ["rules"], {".yaml", ".yml", ".md"}, 8, True),
    ("opa_policy_code", "https://github.com/open-policy-agent/opa.git", ["docs/content", "v1/rego"], {".md", ".go", ".rego"}, 18, False),
    ("trivy_iac_checks", "https://github.com/aquasecurity/trivy-checks.git", ["checks"], {".rego", ".yaml", ".yml", ".md"}, 18, True),
    ("rustcrypto_aeads", "https://github.com/RustCrypto/AEADs.git", ["."], {".rs", ".md", ".toml"}, 10, False),
    ("rustcrypto_kems", "https://github.com/RustCrypto/KEMs.git", ["."], {".rs", ".md", ".toml"}, 8, False),
    ("google_tink_docs", "https://github.com/tink-crypto/tink.git", ["docs"], {".md"}, 8, False),
    ("openssl_docs", "https://github.com/openssl/openssl.git", ["doc/man3", "doc/man7"], {".pod", ".md"}, 18, False),
]

# 2. 60+ Core Defensive Cybersecurity & Cryptography Concepts for 6-Language Wikimedia QID Bridges
CYBERSEC_WIKI_TOPICS = [
    "Computer security", "Information security", "Network security", "Application security",
    "Cryptography", "Public-key cryptography", "Symmetric-key algorithm",
    "Advanced Encryption Standard", "RSA (cryptosystem)", "Elliptic-curve cryptography",
    "Post-quantum cryptography", "Lattice-based cryptography", "Cryptographic hash function",
    "SHA-3", "SHA-2", "HMAC", "Authenticated encryption", "Diffie–Hellman key exchange",
    "Transport Layer Security", "HTTPS", "Public key infrastructure", "Digital signature",
    "X.509", "Kerberos (protocol)", "OAuth", "OpenID Connect", "JSON Web Token",
    "Multi-factor authentication", "Passkey (credential)", "Access control",
    "Role-based access control", "Zero trust security model", "Principle of least privilege",
    "Defense in depth (computing)", "Firewall (computing)", "Intrusion detection system",
    "Security information and event management", "Virtual private network", "IPsec",
    "WireGuard", "DNSSEC", "Sandbox (computer security)", "Memory safety",
    "Address space layout randomization", "Data Execution Prevention", "Trusted Platform Module",
    "Hardware security module", "Secure boot", "Static program analysis", "Formal verification",
    "Fuzzing", "Software supply chain", "OWASP", "Common Vulnerabilities and Exposures",
    "Common Weakness Enumeration", "SQL injection", "Cross-site scripting",
    "Cross-site request forgery", "Server-side request forgery", "Buffer overflow",
    "Differential privacy", "Zero-knowledge proof", "Homomorphic encryption",
    "Secure multi-party computation", "Incident response", "Digital forensics",
    "Threat model", "Security audit", "Penetration test", "DevSecOps",
]

# 3. 6-Language Single-Term Security/Crypto Queries for OpenAlex (2010-2026, avoids AND-starvation & cursor 401)
OPENALEX_SEC_QUERIES = {
    "en": ["cybersecurity", "cryptography", "secure coding"],
    "ja": ["情報セキュリティ", "サイバーセキュリティ", "暗号"],
    "id": ["keamanan siber", "kriptografi", "keamanan informasi"],
    "ko": ["정보보안", "사이버 보안", "암호학"],
    "zh": ["网络安全", "信息安全", "密码学"],
    "ar": ["الأمن السيبراني", "أمن المعلومات", "التشفير"],
}


def http_get_text(url: str, timeout: int = 40) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def clean_defensive_doc(raw: str, is_markdown: bool, is_rule_yaml: bool, keep_code: bool, strip_html: bool = False) -> str:
    txt = raw.replace("\r\n", "\n").replace("\r", "\n").replace("<|end|>", "").replace("<|endoftext|>", "")
    txt = c180.RE_CTRL.sub("", txt)
    if "\x00" in txt or "\ufffd" in txt:
        return ""
    if c180.RE_DISTILL_OR_FOREIGN_TAG.search(txt) or RE_OFFENSIVE_EXCLUDE.search(txt[:8000]):
        return ""
    if is_markdown:
        txt, _, _ = scv2.clean_mdn_markdown(txt, strip_html_outside_code=strip_html)
    elif not is_rule_yaml and keep_code:
        txt, _ = c180.RE_LICENSE_HDR.subn("// [permissive-license-header]\n", txt, count=1)
    return txt.strip()


def sparse_clone(url: str, subdirs: list[str], clone_dir: Path) -> bool:
    use_sparse = subdirs != ["."]
    cmd = ["git", "clone", "--depth", "1", "--filter=blob:none"]
    if use_sparse:
        cmd.append("--sparse")
    cmd.extend([url, str(clone_dir)])
    rc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if rc.returncode != 0:
        print(f"  [WARN] git clone failed {url}: {rc.stderr.strip()[:140]}", flush=True)
        return False
    if use_sparse:
        sp = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(clone_dir), "sparse-checkout", "set", *subdirs],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        if sp.returncode != 0:
            print(f"  [WARN] sparse-checkout issue {url}: {sp.stderr.strip()[:120]}", flush=True)
    return True


def fetch_defensive_code_and_128k(out_dir: Path, nat_dir: Path, tmp_root: Path) -> tuple[int, int]:
    """
    Fetch strictly defensive cybersecurity code, SAST/SIEM/Falco/OPA/Trivy rules,
    OWASP secure coding guides, and cryptography docs + emit natural 64K-128K
    uncut guides/repos into corpus_128k_natural/!
    """
    print("\n=== [1/4] FETCHING DEFENSIVE CYBERSEC CODE & STANDARDS (2010-2026) ===", flush=True)
    code_out = out_dir / "code" / "cybersec_defensive_code_2026.txt"
    code_out.parent.mkdir(parents=True, exist_ok=True)
    nat_code_out = nat_dir / "code" / "cybersec_defensive_repos_128k.txt"
    nat_code_out.parent.mkdir(parents=True, exist_ok=True)

    seen_h: set[bytes] = set()
    tot_b = tot_d = nat_b = nat_d = 0

    # Repos that also build coherent 64K-128K single-guide/repo documents
    LONG_CTX_SLUGS = {"owasp_cheatsheets", "owasp_asvs_5", "owasp_mastg", "opa_policy_code", "rustcrypto_aeads", "rustcrypto_kems"}

    with code_out.open("w", encoding="utf-8", buffering=4 * MB) as fh_code, nat_code_out.open("w", encoding="utf-8", buffering=4 * MB) as fh_nat:
        for slug, url, subdirs, exts, cap_mb, is_rule_yaml in DEFENSIVE_CODE_REPOS:
            clone_dir = tmp_root / f"sec_{slug}"
            budget = cap_mb * MB
            repo_b = repo_d = 0
            long_parts: list[str] = [f"# === DEFENSIVE SECURITY REPO/GUIDE (64K-128K): {slug} ===\n"]
            long_bytes = len(long_parts[0].encode("utf-8"))
            try:
                if not sparse_clone(url, subdirs, clone_dir):
                    continue
                for r, dnames, fnames in os.walk(clone_dir):
                    dnames[:] = [d for d in dnames if d not in SKIP_DIRS and not (slug == "owasp_llm_top10" and d == "translations")]
                    for fn in sorted(fnames):
                        if repo_b >= budget:
                            break
                        p = Path(r) / fn
                        if p.suffix.lower() not in exts:
                            continue
                        if fn.lower() in ("license", "license.md", "code_of_conduct.md", "contributing.md", "changelog.md"):
                            continue
                        try:
                            raw = p.read_text(encoding="utf-8", errors="ignore")
                        except Exception:
                            continue
                        if len(raw) < 150 or len(raw) > 250_000:
                            continue
                        cleaned = clean_defensive_doc(raw, is_markdown=(p.suffix.lower() == ".md"), is_rule_yaml=is_rule_yaml, keep_code=True)
                        if len(cleaned) < 150:
                            continue
                        h = hashlib.sha256(c180.RE_WS.sub(" ", cleaned.lower()).encode("utf-8", errors="ignore")).digest()[:16]
                        if h in seen_h:
                            continue
                        seen_h.add(h)
                        rel = p.relative_to(clone_dir).as_posix()

                        if slug in LONG_CTX_SLUGS:
                            # Emit into natural 64K-128K coherent guide/repo (avoids duplicating into 4K file!)
                            piece = f"\n// === FILE: {slug}/{rel} ===\n{cleaned}\n"
                            pb = len(piece.encode("utf-8"))
                            if long_bytes + pb > 360_000 and long_bytes >= 120_000:
                                rec_nat = "".join(long_parts) + DOC_SEP
                                fh_nat.write(rec_nat)
                                nb = len(rec_nat.encode("utf-8"))
                                nat_b += nb; nat_d += 1; repo_b += nb; repo_d += 1
                                long_parts = [f"# === DEFENSIVE SECURITY REPO/GUIDE (64K-128K, cont.): {slug} ===\n"]
                                long_bytes = len(long_parts[0].encode("utf-8"))
                            long_parts.append(piece)
                            long_bytes += pb
                        else:
                            rec = f"# [cybersec_defensive/{slug}] {rel}\n{cleaned}{DOC_SEP}"
                            nb = len(rec.encode("utf-8"))
                            fh_code.write(rec)
                            tot_b += nb; tot_d += 1; repo_b += nb; repo_d += 1
                    if repo_b >= budget:
                        break
                if slug in LONG_CTX_SLUGS and long_bytes >= 40_000:
                    rec_nat = "".join(long_parts) + DOC_SEP
                    fh_nat.write(rec_nat)
                    nb = len(rec_nat.encode("utf-8"))
                    nat_b += nb; nat_d += 1; repo_b += nb; repo_d += 1
            finally:
                shutil.rmtree(clone_dir, ignore_errors=True)
            tag = "128K-GUIDE" if slug in LONG_CTX_SLUGS else "CODE-RULES"
            print(f"  [{tag:10s}] {slug:20s} -> {repo_b/MB:5.2f} MiB ({repo_d:4d} docs)", flush=True)

    print(f"  -> 4K-32K Defensive Code: {tot_b/MB:.2f} MiB ({tot_d:,} docs) | 64K-128K Guides/Repos: {nat_b/MB:.2f} MiB ({nat_d:,} docs)", flush=True)
    return tot_b + nat_b, tot_d + nat_d


def fetch_owasp_multilingual_bridges(out_dir: Path, tmp_root: Path) -> tuple[int, int]:
    """
    Build 1-to-1 aligned multilingual OWASP security documents across ALL 6 target languages
    (EN, JA, ID, KO, ZH, AR) from official OWASP GitHub repos (2010-2025) — ZERO duplication of EN!
    Also emits native single-language OWASP editions into each language bucket.
    """
    print("\n=== [2/4] FETCHING OWASP 6-LANGUAGE PARALLEL & NATIVE DOCS (2010-2025) ===", flush=True)
    bridge_out = out_dir / "mixed" / "owasp_parallel_6lang.txt"
    bridge_out.parent.mkdir(parents=True, exist_ok=True)
    lang_buffers: dict[str, list[str]] = collections.defaultdict(list)
    bridge_docs: list[str] = []

    # 2a. OWASP/Top10 (2010, 2013, 2017, 2021 [en,ar,id,ja,zh-Hant,zh-TW], 2025)
    t10_dir = tmp_root / "owasp_top10"
    try:
        if sparse_clone("https://github.com/OWASP/Top10.git", ["2010", "2013", "2017", "2021/docs", "2025"], t10_dir):
            # 1-to-1 parallel alignment for 2021 docs across EN/AR/ID/JA/ZH
            en_dir = t10_dir / "2021" / "docs" / "en"
            loc_map = [("ja", "ja"), ("id", "id"), ("ar", "ar"), ("zh-Hant", "zh"), ("zh-TW", "zh")]
            if en_dir.exists():
                for en_md in sorted(en_dir.glob("*.md")):
                    en_c = clean_defensive_doc(en_md.read_text(encoding="utf-8", errors="ignore"), True, False, False, strip_html=True)
                    if len(en_c) < 250:
                        continue
                    parts = [f"{LANG_TAGS['en']}\n{en_c}"]
                    used_langs: set[str] = set()
                    for folder, lg in loc_map:
                        if lg in used_langs:
                            continue
                        tr_p = t10_dir / "2021" / "docs" / folder / en_md.name
                        if tr_p.exists():
                            tr_c = clean_defensive_doc(tr_p.read_text(encoding="utf-8", errors="ignore"), True, False, False, strip_html=True)
                            if len(tr_c) >= 200:
                                parts.append(f"<|translate|>{LANG_TAGS[lg]}\n{tr_c}")
                                used_langs.add(lg)
                    if len(parts) >= 2:
                        bridge_docs.append("\n".join(parts))
            # 2025 + historical 2010/2013/2017 EN evolution
            for yr in ("2025", "2017", "2013", "2010"):
                ydir = t10_dir / yr
                if not ydir.exists():
                    continue
                for md in sorted(ydir.rglob("*.md")):
                    c = clean_defensive_doc(md.read_text(encoding="utf-8", errors="ignore"), True, False, False, strip_html=True)
                    if len(c) >= 250 and c180.detect_lang_6(c) == "en":
                        lang_buffers["english"].append(f"# [OWASP Top 10 ({yr})] {md.stem}\n{c}")
    finally:
        shutil.rmtree(t10_dir, ignore_errors=True)

    # 2b. OWASP/API-Security (EN <-> ID 2023 edition)
    api_dir = tmp_root / "owasp_api"
    try:
        if sparse_clone("https://github.com/OWASP/API-Security.git", ["editions/2023/en", "editions/2023/id"], api_dir):
            en_api = api_dir / "editions" / "2023" / "en"
            id_api = api_dir / "editions" / "2023" / "id"
            if en_api.exists():
                for en_md in sorted(en_api.rglob("*.md")):
                    rel = en_md.relative_to(en_api)
                    en_c = clean_defensive_doc(en_md.read_text(encoding="utf-8", errors="ignore"), True, False, False)
                    if len(en_c) < 250:
                        continue
                    id_md = id_api / rel
                    if id_md.exists():
                        id_c = clean_defensive_doc(id_md.read_text(encoding="utf-8", errors="ignore"), True, False, False, strip_html=True)
                        if len(id_c) >= 200:
                            bridge_docs.append(f"{LANG_TAGS['en']}\n{en_c}\n<|translate|>{LANG_TAGS['id']}\n{id_c}")
                            continue
                    lang_buffers["english"].append(en_c)
    finally:
        shutil.rmtree(api_dir, ignore_errors=True)

    # 2c. OWASP LLM Top 10 v2.0 (EN <-> JA, KO, ZH-CN)
    llm_dir = tmp_root / "owasp_llm"
    try:
        if sparse_clone(
            "https://github.com/OWASP/www-project-top-10-for-large-language-model-applications.git",
            ["2_0_vulns"],
            llm_dir,
        ):
            v2 = llm_dir / "2_0_vulns"
            tr_root = v2 / "translations"
            loc_map_llm = [("ja-JP", "ja"), ("ko-KR", "ko"), ("zh-CN", "zh")]
            for en_md in sorted(v2.glob("LLM*.md")):
                en_c = clean_defensive_doc(en_md.read_text(encoding="utf-8", errors="ignore"), True, False, False)
                if len(en_c) < 250:
                    continue
                parts = [f"{LANG_TAGS['en']}\n{en_c}"]
                for folder, lg in loc_map_llm:
                    # Match by prefix LLM01..LLM10
                    pref = en_md.name[:5]
                    cands = list((tr_root / folder).glob(f"{pref}*.md")) if (tr_root / folder).exists() else []
                    if cands:
                        tr_c = clean_defensive_doc(cands[0].read_text(encoding="utf-8", errors="ignore"), True, False, False, strip_html=True)
                        if len(tr_c) >= 200:
                            parts.append(f"<|translate|>{LANG_TAGS[lg]}\n{tr_c}")
                if len(parts) >= 2:
                    bridge_docs.append("\n".join(parts))
    finally:
        shutil.rmtree(llm_dir, ignore_errors=True)

    # Write consolidated parallel bridges & native language docs
    tot_b = tot_d = 0
    with bridge_out.open("w", encoding="utf-8") as fh:
        for d in bridge_docs:
            rec = d + DOC_SEP
            fh.write(rec)
            tot_b += len(rec.encode("utf-8"))
            tot_d += 1
    print(f"  [OWASP-BRIDGE] {bridge_out.name}: {tot_b/MB:.2f} MiB ({tot_d:,} multi-lang aligned docs)", flush=True)

    for bucket, docs in lang_buffers.items():
        if not docs:
            continue
        p = out_dir / bucket / f"owasp_native_{bucket}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        seen: set[bytes] = set()
        b_w = d_w = 0
        with p.open("w", encoding="utf-8") as fh:
            for d in docs:
                h = hashlib.sha256(c180.RE_WS.sub(" ", d.lower()).encode("utf-8", errors="ignore")).digest()[:16]
                if h in seen:
                    continue
                seen.add(h)
                rec = d + DOC_SEP
                fh.write(rec)
                b_w += len(rec.encode("utf-8"))
                d_w += 1
        tot_b += b_w; tot_d += d_w
        print(f"  [OWASP-{bucket[:2].upper()}]    {p.name:28s}: {b_w/MB:5.2f} MiB ({d_w:3d} docs)", flush=True)
    return tot_b, tot_d


def fetch_wiki_qid_cybersec_6lang(out_dir: Path) -> tuple[int, int]:
    """Build 6-language QID-aligned comparable Wikipedia Security & Cryptography articles using polite batching."""
    print("\n=== [3/4] FETCHING WIKIMEDIA 6-LANGUAGE CYBERSEC & CRYPTO BRIDGES (BATCHED) ===", flush=True)
    out_p = out_dir / "mixed" / "wiki_qid_cybersec_6lang.txt"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    target_langs = ["ja", "id", "ko", "zh", "ar"]
    written = docs = 0

    def _get_json_retry(url: str) -> dict:
        for attempt in range(3):
            try:
                return json.loads(http_get_text(url))
            except Exception as e:
                if "429" in str(e) and attempt < 2:
                    time.sleep(4.0 * (attempt + 1))
                    continue
                raise
        return {}

    def _batch_extracts(lang: str, titles: list[str]) -> dict[str, str]:
        res: dict[str, str] = {}
        # Fetch in chunks of 10 titles with polite 1.2s spacing
        for i in range(0, len(titles), 10):
            batch = titles[i : i + 10]
            params = urllib.parse.urlencode({
                "action": "query", "prop": "extracts", "explaintext": "1",
                "exintro": "1", "exlimit": "20", "titles": "|".join(batch), "format": "json",
            })
            try:
                data = _get_json_retry(f"https://{lang}.wikipedia.org/w/api.php?{params}")
                for p in ((data.get("query") or {}).get("pages") or {}).values():
                    t = p.get("title") or ""
                    ext = c180.RE_CTRL.sub("", (p.get("extract") or "").strip())
                    if t and len(ext) >= 120:
                        res[t] = ext
            except Exception as e:
                print(f"  [WARN] wiki batch ({lang}): {e}", flush=True)
            time.sleep(1.2)
        return res

    # Step 1: Fetch EN extracts + langlinks in chunks of 10 titles
    en_pages: list[tuple[str, str, dict[str, str]]] = []
    lang_titles_needed: dict[str, list[str]] = collections.defaultdict(list)
    for i in range(0, len(CYBERSEC_WIKI_TOPICS), 10):
        batch = CYBERSEC_WIKI_TOPICS[i : i + 10]
        params = urllib.parse.urlencode({
            "action": "query", "prop": "langlinks|extracts", "lllimit": "500",
            "explaintext": "1", "exintro": "1", "exlimit": "20",
            "titles": "|".join(batch), "format": "json",
        })
        try:
            data = _get_json_retry(f"https://en.wikipedia.org/w/api.php?{params}")
            for p in ((data.get("query") or {}).get("pages") or {}).values():
                t = p.get("title") or ""
                en_ext = c180.RE_CTRL.sub("", (p.get("extract") or "").strip())
                if len(en_ext) < 150:
                    continue
                ll_map = {ll["lang"]: ll["*"] for ll in p.get("langlinks", []) if ll.get("lang") in target_langs}
                en_pages.append((t, en_ext, ll_map))
                for lg, lt in ll_map.items():
                    lang_titles_needed[lg].append(lt)
        except Exception as e:
            print(f"  [WARN] wiki EN batch: {e}", flush=True)
        time.sleep(1.2)

    # Step 2: Fetch each target language in batches of 10
    tr_extracts: dict[str, dict[str, str]] = {}
    for lg in target_langs:
        if lang_titles_needed[lg]:
            tr_extracts[lg] = _batch_extracts(lg, list(dict.fromkeys(lang_titles_needed[lg])))

    # Step 3: Assemble 6-language aligned documents
    with out_p.open("w", encoding="utf-8") as fh:
        for title, en_ext, ll_map in en_pages:
            parts = [f"{LANG_TAGS['en']} # {title}\n{en_ext}"]
            for lg in target_langs:
                lt = ll_map.get(lg)
                if lt and lt in tr_extracts.get(lg, {}):
                    parts.append(f"<|translate|>{LANG_TAGS[lg]} # {lt}\n{tr_extracts[lg][lt]}")
            if len(parts) >= 3:
                rec = "\n".join(parts) + DOC_SEP
                fh.write(rec)
                written += len(rec.encode("utf-8"))
                docs += 1
    print(f"  [WIKI-CYBER6L] {out_p.name}: {written/MB:.2f} MiB ({docs:,} 6-lang concept docs)", flush=True)
    return written, docs


def reconstruct_openalex_abstract(inv_idx: dict | None) -> str:
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    max_pos = max((max(v) for v in inv_idx.values() if v), default=0)
    if max_pos <= 0 or max_pos > 20000:
        return ""
    words = [""] * (max_pos + 1)
    for w, poss in inv_idx.items():
        for p in poss:
            words[p] = w
    return " ".join(w for w in words if w).strip()


def fetch_science_cybersec_2010_2026(out_dir: Path, min_year: int = 2010, max_openalex_per_lang: int = 400, max_arxiv: int = 800, do_openalex: bool = True, do_arxiv: bool = True) -> tuple[int, int]:
    """
    Fetch 2010-2026 peer-reviewed open-access defensive cybersecurity & cryptography research:
      - OpenAlex across ALL 6 languages (EN, JA, ID, KO, ZH, AR) with single-term queries + V2 Zenodo spam guard!
      - arXiv cs.CR (Cryptography and Security) spanning 2010-2026 stratified across eras!
    """
    print(f"\n=== [4/4] FETCHING DEFENSIVE CYBERSEC RESEARCH ({min_year}-2026, openalex={do_openalex}, arxiv={do_arxiv}) ===", flush=True)
    tot_b = tot_d = 0
    seen_h: set[bytes] = set()

    # 4a. OpenAlex 6 languages (2010-2026) using single-term queries (no cursor 401!)
    if do_openalex:
        for lang, queries in OPENALEX_SEC_QUERIES.items():
            bucket = OPENALEX_LANG_MAP[lang]
            out_p = out_dir / bucket / f"openalex_cybersec_{lang}_{min_year}_2026.txt"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fetched = b_w = 0
            with out_p.open("w", encoding="utf-8") as fh:
                for qterm in queries:
                    if fetched >= max_openalex_per_lang:
                        break
                    per_page = min(200, max_openalex_per_lang - fetched)
                    flt = f"is_oa:true,has_abstract:true,language:{lang},publication_year:>{min_year - 1}"
                    params = {
                        "search": qterm,
                        "filter": flt,
                        "per-page": str(per_page),
                        "page": "1",
                        "select": "id,title,publication_year,primary_topic,abstract_inverted_index,language",
                    }
                    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
                    try:
                        payload = json.loads(http_get_text(url))
                    except Exception as e:
                        print(f"  [WARN] OpenAlex sec ({lang}, '{qterm}'): {e}", flush=True)
                        continue
                    for w in payload.get("results") or []:
                        title = c180.RE_CTRL.sub("", (w.get("title") or "").strip())
                        abstract = c180.RE_CTRL.sub("", reconstruct_openalex_abstract(w.get("abstract_inverted_index")))
                        if len(abstract) < 120 or not title or "\ufffd" in title or "\ufffd" in abstract:
                            continue
                        blob = f"{title}\n{abstract}"
                        if scv2.RE_OPENALEX_SPAM.search(blob) or RE_OFFENSIVE_EXCLUDE.search(blob):
                            continue
                        if c180.detect_lang_6(blob) != lang:
                            continue
                        h = hashlib.sha256(c180.RE_WS.sub(" ", abstract.lower()).encode("utf-8", errors="ignore")).digest()[:16]
                        if h in seen_h:
                            continue
                        seen_h.add(h)
                        topic = (w.get("primary_topic") or {}).get("display_name") or "Cybersecurity"
                        yr = w.get("publication_year") or min_year
                        rec = f"# [{topic} | {lang.upper()} | {yr}] {title}\n\n{abstract}{DOC_SEP}"
                        fh.write(rec)
                        nb = len(rec.encode("utf-8"))
                        b_w += nb; tot_b += nb; fetched += 1; tot_d += 1
                    time.sleep(0.4)
            print(f"  [OpenAlex-SEC {lang.upper()}] {out_p.name:40s}: {b_w/MB:5.2f} MiB ({fetched:4d} docs)", flush=True)

    # 4b. arXiv cs.CR stratified 2010-2026
    if do_arxiv:
        arxiv_out = out_dir / "english" / f"arxiv_cs_cr_{min_year}_2026.txt"
        arxiv_out.parent.mkdir(parents=True, exist_ok=True)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        era_slices = [
            ("202401010000", "202612312359", max_arxiv // 2),
            ("201801010000", "202312312359", max_arxiv // 4),
            (f"{min_year}01010000", "201712312359", max_arxiv // 4),
        ]
        arx_b = arx_d = 0
        with arxiv_out.open("w", encoding="utf-8") as fh:
            for d_from, d_to, cap in era_slices:
                start = 0
                while start < cap:
                    batch = min(100, cap - start)
                    q = urllib.parse.quote(f"cat:cs.CR AND submittedDate:[{d_from} TO {d_to}]")
                    url = f"https://export.arxiv.org/api/query?search_query={q}&start={start}&max_results={batch}&sortBy=submittedDate&sortOrder=descending"
                    try:
                        root = ET.fromstring(http_get_text(url))
                    except Exception as e:
                        print(f"  [WARN] arXiv cs.CR {d_from[:4]}-{d_to[:4]}: {e}", flush=True)
                        break
                    entries = root.findall("atom:entry", ns)
                    if not entries:
                        break
                    for entry in entries:
                        pub = (entry.findtext("atom:published", "", ns) or "")[:4]
                        title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
                        summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
                        if len(summary) < 160:
                            continue
                        blob = f"{title}\n{summary}"
                        if RE_OFFENSIVE_EXCLUDE.search(blob):
                            continue
                        h = hashlib.sha256(c180.RE_WS.sub(" ", summary.lower()).encode("utf-8", errors="ignore")).digest()[:16]
                        if h in seen_h:
                            continue
                        seen_h.add(h)
                        rec = f"# [cs.CR | {pub}] {title}\n\n{summary}{DOC_SEP}"
                        fh.write(rec)
                        nb = len(rec.encode("utf-8"))
                        arx_b += nb; tot_b += nb; arx_d += 1; tot_d += 1
                    start += batch
                    time.sleep(3.1)
        print(f"  [arXiv cs.CR]    {arxiv_out.name:40s}: {arx_b/MB:5.2f} MiB ({arx_d:4d} docs)", flush=True)
    return tot_b, tot_d


def main() -> int:
    ap = argparse.ArgumentParser(description="100% Defensive Cybersecurity with Code Fetcher (2010-2026, 6 Languages, Zero Distillation).")
    ap.add_argument("--out_dir", type=Path, default=Path(r"D:\transformer_175b_data\fresh_2026_corpus\cybersec_defensive_2026"))
    ap.add_argument("--nat_dir", type=Path, default=Path(r"D:\transformer_175b_data\corpus_128k_natural"))
    ap.add_argument("--min_year", type=int, default=2010)
    ap.add_argument("--max_openalex_per_lang", type=int, default=400)
    ap.add_argument("--max_arxiv", type=int, default=800)
    ap.add_argument("--modes", default="code,owasp,wiki,science", help="Comma-separated: code,owasp,wiki,science")
    args = ap.parse_args()

    t0 = time.time()
    modes = {m.strip() for m in args.modes.split(",") if m.strip()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="cybersec_def_", dir=r"D:\transformer_175b_data\.tmp"))
    tot_b = tot_d = 0
    try:
        print(f"=== DEFENSIVE CYBERSECURITY WITH CODE (6-LANG, {args.min_year}-2026) -> {args.out_dir} ===", flush=True)
        if "code" in modes:
            b, d = fetch_defensive_code_and_128k(args.out_dir, args.nat_dir, tmp_root)
            tot_b += b; tot_d += d
        if "owasp" in modes:
            b, d = fetch_owasp_multilingual_bridges(args.out_dir, tmp_root)
            tot_b += b; tot_d += d
        if "wiki" in modes:
            b, d = fetch_wiki_qid_cybersec_6lang(args.out_dir)
            tot_b += b; tot_d += d
        if "science" in modes or "openalex" in modes or "arxiv" in modes:
            do_oa = ("science" in modes) or ("openalex" in modes)
            do_ax = ("science" in modes) or ("arxiv" in modes)
            b, d = fetch_science_cybersec_2010_2026(args.out_dir, args.min_year, args.max_openalex_per_lang, args.max_arxiv, do_openalex=do_oa, do_arxiv=do_ax)
            tot_b += b; tot_d += d
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    print(f"\n=== DEFENSIVE CYBERSEC FETCH COMPLETE in {time.time() - t0:.1f}s: {tot_b/MB:.2f} MiB ({tot_d:,} docs) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
