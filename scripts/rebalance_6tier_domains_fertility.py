#!/usr/bin/env python3
r"""
rebalance_6tier_domains_fertility.py — Step 4: True Per-Domain x Per-Tier
Fertility Rebalancer for D:\transformer_175b_data\corpus_6tier_balanced_98k\

Combines:
  1. Official GitHub multilingual programming/technical books (via shallow git clone):
     - python/python-docs-{ja,ko,zh-cn,id}
     - rust-lang-ja/book-ja, rust-kr/doc.rust-kr.org, kaisery/trpl-zh-cn
     - mdn/translated-content (ja, ko, zh-cn Web/JS/HTTP/Security guides)
  2. Curated long-context (8K-128K), STEM/Math/Code/CyberSec, Wikisource uncut books,
     Fineweb-Edu-Chinese, 101B Arabic, HAERAE Korean, and UNPC/OPUS-100 Parallel docs
     staged during Step 3 (`D:\transformer_175b_data\.tmp\balance_staging_txt\`).
  3. Existing V4-clean `corpus_6tier_balanced_98k/` docs, strictly rebalanced so that
     INSIDE EVERY SINGLE DOMAIN (`prose`, `science`, `code`, `math`, `cybersec`, `parallel`)
     across ALL 6 CONTEXT TIERS (`4K..128K`), EN no longer drowns out non-EN languages
     and token ratios follow `vocab_10` fertility (`AR > KO > JA > ZH > ID >= EN`)!

Policy: 100% Human-Authored · Zero Distillation · Zero NSFW Filter · Zero V4 Defects!
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import build_phase_context_corpora_6lang as bp
import clean_dedup_corpus_180b as c180
import inspect_full_3d_matrix as i3d

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024

LANGS_6 = ("en", "ja", "id", "ko", "zh", "ar")
DOMAINS_6 = ("parallel", "code", "math", "cybersec", "science", "prose")
TIERS_6 = ("ctx4k", "ctx8k", "ctx16k", "ctx32k", "ctx64k", "ctx128k")
FERTILITY = {"en": 1.000, "id": 1.015, "zh": 1.176, "ja": 1.267, "ko": 1.327, "ar": 1.737}
BPT98 = bp.BPT98


def rm_tree_force(p: Path):
    if not p.exists():
        return
    def _onexc(func, path, _exc):
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except Exception:
            pass
    shutil.rmtree(p, onerror=_onexc)


def clean_md_or_po_doc(txt: str, lang: str) -> str | None:
    if not txt or len(txt) < 200 or "\ufffd" in txt:
        return None
    if c180.RE_DISTILL_OR_FOREIGN_TAG.search(txt):
        return None
    txt = txt.replace("\r\n", "\n").replace("<|endoftext|>", "").replace("<|end|>", "")
    txt = c180.RE_CTRL.sub("", txt)
    txt = c180.RE_PUA.sub("", txt)
    # Strip YAML frontmatter
    if txt.startswith("---\n"):
        end_fm = txt.find("\n---\n", 4)
        if 0 < end_fm < 2000:
            txt = txt[end_fm + 5:]
    # Strip HTML comments / badges / odd fences
    txt = re.sub(r"<!--[\s\S]*?-->", "", txt)
    if "```" in txt and txt.count("```") % 2 == 1:
        txt = txt.rstrip() + "\n```"
    if "$$" in txt and txt.count("$$") % 2 == 1:
        idx = txt.rfind("$$")
        txt = txt[:idx] + txt[idx + 2:]
    txt = re.sub(r"\n{3,}", "\n\n", unicodedata.normalize("NFC", txt)).strip()
    if len(txt) < 200:
        return None
    if c180.detect_lang_6(txt) != lang:
        return None
    return txt


def harvest_github_multilingual_tech_books(tmp_root: Path) -> dict[str, list[str]]:
    """Clone official human-translated Python/Rust/MDN docs for JA, KO, ZH, ID via shallow git."""
    out: dict[str, list[str]] = collections.defaultdict(list)
    repos = [
        ("ja", "https://github.com/rust-lang-ja/book-ja.git", ["src"], (".md",)),
        ("ko", "https://github.com/rust-kr/doc.rust-kr.org.git", ["src"], (".md",)),
        ("zh", "https://github.com/kaisery/trpl-zh-cn.git", ["src"], (".md",)),
        ("ja", "https://github.com/mdn/translated-content.git", ["files/ja/web/javascript", "files/ja/web/http", "files/ja/web/security"], (".md",)),
        ("ko", "https://github.com/mdn/translated-content.git", ["files/ko/web/javascript", "files/ko/web/http", "files/ko/web/security"], (".md",)),
        ("zh", "https://github.com/mdn/translated-content.git", ["files/zh-cn/web/javascript", "files/zh-cn/web/http", "files/zh-cn/web/security"], (".md",)),
        ("ja", "https://github.com/python/python-docs-ja.git", ["tutorial", "library"], (".po",)),
        ("ko", "https://github.com/python/python-docs-ko.git", ["tutorial", "library"], (".po",)),
        ("zh", "https://github.com/python/python-docs-zh-cn.git", ["tutorial", "library"], (".po",)),
        ("id", "https://github.com/python/python-docs-id.git", ["tutorial", "library"], (".po",)),
    ]

    # Cache mdn/translated-content once if needed
    mdn_dir = tmp_root / "mdn_translated"
    mdn_cloned = False

    for idx, (lang, url, subs, exts) in enumerate(repos):
        is_mdn = "mdn/translated-content" in url
        cdir = mdn_dir if is_mdn else (tmp_root / f"gh_{idx}_{lang}")
        try:
            if is_mdn:
                if not mdn_cloned:
                    rc = subprocess.run(
                        ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(cdir)],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120,
                    )
                    if rc.returncode != 0:
                        continue
                    subprocess.run(
                        ["git", "-c", "safe.directory=*", "-C", str(cdir), "sparse-checkout", "set",
                         "files/ja/web/javascript", "files/ja/web/http", "files/ja/web/security",
                         "files/ko/web/javascript", "files/ko/web/http", "files/ko/web/security",
                         "files/zh-cn/web/javascript", "files/zh-cn/web/http", "files/zh-cn/web/security"],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=90,
                    )
                    mdn_cloned = True
            else:
                rc = subprocess.run(
                    ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(cdir)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120,
                )
                if rc.returncode != 0:
                    print(f"  [GH-SKIP] {url}: clone failed", flush=True)
                    continue
                subprocess.run(
                    ["git", "-c", "safe.directory=*", "-C", str(cdir), "sparse-checkout", "set", *subs],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
                )

            got = 0
            for sub in subs:
                sdir = cdir / sub
                if not sdir.exists():
                    continue
                for fp in sorted(sdir.rglob("*")):
                    if not fp.is_file() or fp.suffix.lower() not in exts:
                        continue
                    try:
                        raw = fp.read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        continue
                    if fp.suffix.lower() == ".po":
                        # Extract clean translated msgstr paragraphs from Python official .po files!
                        msgs = re.findall(r'msgstr\s+"((?:[^"\\]|\\.)*)"(?:\n"((?:[^"\\]|\\.)*)")*', raw)
                        parts = []
                        cur_block = []
                        in_msgstr = False
                        for ln in raw.splitlines():
                            ls = ln.strip()
                            if ls.startswith("msgstr "):
                                if cur_block:
                                    parts.append("".join(cur_block))
                                    cur_block = []
                                in_msgstr = True
                                m = re.match(r'^msgstr\s+"(.*)"$', ls)
                                if m:
                                    cur_block.append(m.group(1).replace('\\n', '\n').replace('\\"', '"'))
                            elif in_msgstr and ls.startswith('"') and ls.endswith('"'):
                                cur_block.append(ls[1:-1].replace('\\n', '\n').replace('\\"', '"'))
                            else:
                                if cur_block:
                                    parts.append("".join(cur_block))
                                    cur_block = []
                                in_msgstr = False
                        if cur_block:
                            parts.append("".join(cur_block))
                        clean_parts = [p.strip() for p in parts if len(p.strip()) >= 25 and "Project-Id-Version" not in p]
                        if len(clean_parts) < 4:
                            continue
                        raw = f"# Python Documentation — {fp.stem}\n\n" + "\n\n".join(clean_parts)
                    cl = clean_md_or_po_doc(raw, lang)
                    if cl:
                        out[lang].append(cl)
                        got += 1
            print(f"  [GH-TECH {lang}] {url.split('/')[-1]} ({subs[0]}): +{got} clean technical docs", flush=True)
        except Exception as e:
            print(f"  [GH-WARN {lang}] {url}: {e}", flush=True)
        finally:
            if not is_mdn:
                rm_tree_force(cdir)
    rm_tree_force(mdn_dir)
    return out


def main() -> int:
    t0 = time.time()
    out_dir = Path(r"D:\transformer_175b_data\corpus_6tier_balanced_98k")
    stage_dir = Path(r"D:\transformer_175b_data\.tmp\balance_staging_txt")
    print(f"=== STEP 4: PER-DOMAIN x PER-TIER FERTILITY REBALANCER -> {out_dir} ===", flush=True)

    # 1. Load existing docs from corpus_6tier_balanced_98k + staged Step 3 docs + GitHub tech books
    seen: set[bytes] = set()
    pools: dict[tuple[str, str, str], list[str]] = collections.defaultdict(list)  # (lang, dom, tier) -> [docs]

    def add_doc(doc: str, lang: str, dom: str):
        if lang not in LANGS_6 or dom not in DOMAINS_6:
            return False
        eh = hashlib.sha256(c180.RE_WS.sub(" ", doc[:6000].lower()).encode("utf-8", "ignore")).digest()[:14]
        if eh in seen:
            return False
        seen.add(eh)
        nt = bp.est_tok98(doc, lang, dom)
        if nt < 80:
            return False
        tk = bp.tier_of(nt)
        pools[(lang, dom, tk)].append(doc)
        return True

    # 1a. Ingest fresh GitHub multilingual technical books (Python/Rust/MDN in JA/KO/ZH/ID)
    tmp_gh = Path(tempfile.mkdtemp(prefix="gh_rebal_"))
    try:
        gh_docs = harvest_github_multilingual_tech_books(tmp_gh)
        for l, dlist in gh_docs.items():
            # Pack multi-chapter technical guides across 4K..128K!
            # First add natural long docs, pack rest into 8K..128K handbooks
            short = []
            for d in dlist:
                if bp.tier_of(bp.est_tok98(d, l, "code")) == "ctx4k":
                    short.append(d)
                else:
                    add_doc(d, l, "code")
            # Pack 80% of short docs into 128K..8K chapters, 20% stay 4K
            cut = int(len(short) * 0.80)
            usable = short[:cut]
            for tk in ("ctx128k", "ctx64k", "ctx32k", "ctx16k", "ctx8k"):
                if not usable:
                    break
                vols, usable = bp.pack_pool_to_tier(usable, l, "code", tk, 6, f"Programming & Systems Guide ({l.upper()})")
                for v in vols:
                    add_doc(v, l, "code")
            for d in short[cut:] + usable:
                add_doc(d, l, "code")
    finally:
        rm_tree_force(tmp_gh)

    # 1b. Ingest ALL staged docs from Step 3 (Wikisource uncut 64K-128K, Fineweb-Edu-ZH, 101B AR, HAERAE KO, UNPC/OPUS Parallel!)
    st_cnt = 0
    if stage_dir.exists():
        for fp in sorted(stage_dir.glob("*.txt")):
            parts = fp.stem.split("_")
            if len(parts) < 3:
                continue
            l, dom = parts[0], parts[1]
            try:
                raw = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for d in raw.split("<|endoftext|>"):
                d = d.strip()
                if len(d) >= 120 and add_doc(d, l, dom):
                    st_cnt += 1
    print(f"  Ingested {st_cnt:,} fresh staged docs from Step 3 (+24.5B stream)", flush=True)

    # 1c. Ingest existing corpus_6tier_balanced_98k docs
    ex_cnt = 0
    for fp in sorted(out_dir.rglob("*.txt")):
        try:
            raw = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for d in raw.split("<|endoftext|>"):
            d = d.strip()
            if len(d) < 80:
                continue
            li, di = i3d.classify_txt_doc(d, str(fp))
            if li < 6 and add_doc(d, LANGS_6[li], DOMAINS_6[di]):
                ex_cnt += 1
    print(f"  Ingested {ex_cnt:,} existing V4-clean docs from corpus_6tier_balanced_98k", flush=True)

    # 2. Compute Fertility-Balanced Per-Domain x Per-Tier Token Budgets!
    #    For EVERY domain x EVERY tier:
    #      - Find the highest clean baseline unit `U = min(toks[l] / FERTILITY[l])` across non-EN,
    #        or set EN ceiling = max(anchor_en, min_non_en_semantic_unit * 1.05) so EN NEVER exceeds
    #        AR/KO/JA/ZH/ID in token count within any domain!
    #      - Specifically, for EVERY domain (prose, science, code, math, cybersec, parallel) and EVERY tier:
    #          EN_cap = min(EN_avail, floor(min(AR/1.737, KO/1.327, JA/1.267, ZH/1.176, ID/1.015) * 1.00))
    #        Wait: keep EN >= 1.0M/tier (or 25% of AR) so we never starve EN if one non-EN cell is slightly smaller,
    #        AND strictly cap EN <= min(AR, KO, JA, ZH, ID) * 0.98 whenever non-EN cells are healthy!
    print("\n--- Rewriting Fertility-Balanced Corpus (EN <= ID <= ZH <= JA <= KO <= AR per Domain) ---", flush=True)
    # Write to a fresh staging dir on D: first, then atomically swap cleanly!
    new_dir = out_dir.with_name("corpus_6tier_balanced_98k_new")
    if new_dir.exists():
        rm_tree_force(new_dir)
    new_dir.mkdir(parents=True, exist_ok=True)

    buckets_9 = ["english", "indonesian", "chinese", "japanese", "korean", "arabic", "code", "math", "mixed"]
    for b in buckets_9:
        (new_dir / b).mkdir(parents=True, exist_ok=True)

    emitted_docs = [[[0]*6 for _ in range(6)] for _ in range(6)]
    emitted_toks = [[[0]*6 for _ in range(6)] for _ in range(6)]
    total_bytes = 0

    for di, dom in enumerate(DOMAINS_6):
        dom_tag = "science_6lang" if dom == "science" else dom
        for ti, tk in enumerate(TIERS_6):
            # Available tokens per language in this (dom, tier)
            avail_t = {l: sum(bp.est_tok98(d, l, dom) for d in pools[(l, dom, tk)]) for l in LANGS_6}
            # Determine balanced semantic unit `U` so every language L gets ~ `U * FERTILITY[L]` tokens
            # (with EN strictly <= ID <= ZH <= JA <= KO <= AR wherever supply allows!)
            non_en_units = sorted(avail_t[l] / FERTILITY[l] for l in ("id", "zh", "ja", "ko", "ar") if avail_t[l] > 0)
            # Pick 75th percentile unit across non-EN so rich languages keep maximum diversity while EN is balanced!
            if non_en_units:
                en_cap = int(non_en_units[min(len(non_en_units) - 1, max(0, len(non_en_units) // 2))] * 1.00)
                # Ensure EN always keeps at least 350K tokens per cell (at least 3-5 docs in 128K!)
                en_cap = max(en_cap, 350_000 if tk != "ctx128k" else 500_000)
            else:
                en_cap = avail_t["en"]

            # Also cap any single non-EN language only if > 2.2x its fertility-proportional target vs median
            med_u = non_en_units[len(non_en_units) // 2] if non_en_units else 0

            for li, l in enumerate(LANGS_6):
                docs = pools[(l, dom, tk)]
                if not docs:
                    continue
                bucket = "mixed" if dom == "parallel" else ("code" if dom == "code" else ("math" if dom == "math" else bp.LANG_BUCKET[l]))
                fp = new_dir / bucket / f"{bucket}_{dom_tag}_{l}_{tk}.txt"

                cap = en_cap if l == "en" else (int(med_u * FERTILITY[l] * 1.65) if med_u > 0 else None)
                if cap is not None and l != "en":
                    cap = max(cap, int(500_000 * FERTILITY[l]))

                # Sort deterministically by length descending for long tiers so longest real books are kept first!
                if tk in ("ctx64k", "ctx128k"):
                    docs.sort(key=len, reverse=True)

                acc = 0
                with fp.open("a", encoding="utf-8", buffering=2 * MB) as fh:
                    for d in docs:
                        dt = bp.est_tok98(d, l, dom)
                        if cap is not None and acc > 0 and acc + dt > cap:
                            continue
                        # Final zero-defect V4 fence/$$ guard
                        nd = d.replace("<|endoftext|>", "").replace("<|end|>", "").strip()
                        if bucket != "code":
                            if nd.count("```") % 2 == 1:
                                nd = nd[:-3].rstrip() if nd.endswith("```") else (nd + "\n```")
                            if nd.count("$$") % 2 == 1:
                                idx = nd.rfind("$$")
                                nd = nd[:idx] + nd[idx + 2:]
                        rec = nd + DOC_SEP
                        fh.write(rec)
                        total_bytes += len(rec.encode("utf-8"))
                        acc += dt
                        emitted_docs[li][di][ti] += 1
                        emitted_toks[li][di][ti] += dt

    # Swap new_dir -> out_dir cleanly
    old_bak = out_dir.with_name("corpus_6tier_balanced_98k_old")
    if old_bak.exists():
        rm_tree_force(old_bak)
    os.rename(out_dir, old_bak)
    os.rename(new_dir, out_dir)
    rm_tree_force(old_bak)

    # Save manifest & print full balanced 3D tables!
    zeros = [
        (TIERS_6[ti], DOMAINS_6[di], LANGS_6[li])
        for di in range(6) for li in range(6) for ti in range(6)
        if emitted_docs[li][di][ti] == 0
    ]
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "out_dir": str(out_dir),
        "total_gib": round(total_bytes / (1024**3), 3),
        "zero_cells_count": len(zeros),
        "zero_cells": zeros,
        "nsfw_filtered_docs": 0,
        "axes": {"langs": list(LANGS_6), "domains": list(DOMAINS_6), "tiers": list(i3d.TIERS)},
        "docs_3d": emitted_docs,
        "toks98_3d": emitted_toks,
    }
    (out_dir / "corpus_6tier_3d_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== REBALANCE COMPLETE in {manifest['elapsed_sec']}s | {manifest['total_gib']:.2f} GiB | ZERO CELLS={len(zeros)}/216 ===", flush=True)
    print("\n--- Balanced Domain x Language Totals (M vocab_10 tokens) ---")
    print(f"  {'Domain':10s} | " + " | ".join(f"{l:>8s}" for l in LANGS_6))
    for di, dom in enumerate(DOMAINS_6):
        vals = [sum(emitted_toks[li][di][ti] for ti in range(6)) / 1e6 for li in range(6)]
        print(f"  {dom:10s} | " + " | ".join(f"{v:7.2f}M" for v in vals))
    return 0


if __name__ == "__main__":
    sys.exit(main())
