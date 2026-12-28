#!/usr/bin/env python3
r"""
fill_domain_6lang_gaps.py — Zero-Distillation 6-Language (EN/JA/ID/KO/ZH/AR)
Domain Coverage Filler for Tier A 1.37B (180B budget).

Closes EVERY real Domain x 6-Language gap found in our audit:
  1. Science & Academic (science_6lang/):
     - OpenAlex Open-Access (2015-2026) across JA, ID, KO, ZH, AR, EN
       (Natural Sciences, Applied Sciences, Medicine, Social Sciences, Humanities)
     - Wikipedia 6-Language QID-aligned Science/Medicine/Social/Humanities full articles
       + 6-Language <|translate|> parallel bridges
  2. Mathematics (math_6lang/):
     - Wikipedia 6-Language QID-aligned Mathematics articles (100+ core math topics)
       + 6-Language <|translate|> Math parallel bridges
     - OpenAlex Mathematics OA (field:26) across EN, JA, ID, KO, ZH, AR
  3. Code & Technical Docs (code_docs_6lang/):
     - Pro Git 2nd Edition Official Human Translations in ALL 6 LANGUAGES
       (progit2, progit2-ja, progit2-id, progit2-ko, progit2-zh, progit2-ar)
       + 1-to-1 chapter-aligned 6-Language <|translate|> technical bridges!
     - Wikipedia 6-Language QID-aligned CS, Algorithms & Programming articles (100+ topics)
       + 6-Language <|translate|> CS parallel bridges
     - OpenAlex Computer Science OA (field:17) across JA, ID, KO, ZH, AR
  4. Books 128K Indonesian Boost:
     - Full multi-chapter Indonesian Wikibooks textbooks -> corpus_128k_natural/indonesian/

100% Human-Authored · 100% Open-Access · Zero Distillation · Zero NSFW Filter ·
V4 Structural Cleanliness + Strict 6-Language LID Verification!
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import html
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
import urllib.parse
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, r"D:\transformer_175b_data\.tmp")
import clean_dedup_corpus_180b as c180
import deep_scan_full_exhaustive as ds
import integrate_korpus_bahasa_into_180b as ikb

ROOT_REPO = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT_REPO))
from llm_data_pipeline.common.clkt_schema import CANONICAL_LANG_TAGS, LANGS as LANGS_6  # noqa: E402
from llm_data_pipeline.mixing.crosslingual import render_interleaved, rotate_interleaved_order  # noqa: E402

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024
UA = "transformer-1b-cuda-6lang-filler/1.0 (https://github.com/DaffaNaufalRachmat123/transformer_1b_cuda)"

LANG_TO_BUCKET = {
    "en": ("english", CANONICAL_LANG_TAGS["en"]),
    "ja": ("japanese", CANONICAL_LANG_TAGS["ja"]),
    "id": ("indonesian", CANONICAL_LANG_TAGS["id"]),
    "ko": ("korean", CANONICAL_LANG_TAGS["ko"]),
    "zh": ("chinese", CANONICAL_LANG_TAGS["zh"]),
    "ar": ("arabic", CANONICAL_LANG_TAGS["ar"]),
}

OPENALEX_SPAM = (
    "大規模言語モデル", "ASI-NARCISSUS", "kova-sigelo",
    "register appendices", "conclusion strength never exceeds",
)

# ---------------------------------------------------------------------------
# Curated QID-Aligned Seed Topics (100% Human Wikipedia across EN/JA/ID/KO/ZH/AR)
# ---------------------------------------------------------------------------
SCIENCE_TOPICS = [
    # Physics & Astronomy
    "Quantum mechanics", "General relativity", "Special relativity", "Thermodynamics",
    "Electromagnetism", "Classical mechanics", "Statistical mechanics", "Optics",
    "Nuclear physics", "Particle physics", "Quantum electrodynamics", "Standard Model",
    "Superconductivity", "Semiconductor", "Laser", "Black hole", "Big Bang", "Dark matter",
    "Galaxy", "Solar System", "Exoplanet", "Gravitational wave", "Fluid dynamics", "Plasma (physics)",
    # Chemistry & Materials
    "Organic chemistry", "Inorganic chemistry", "Physical chemistry", "Biochemistry",
    "Periodic table", "Chemical bond", "Electrochemistry", "Polymer", "Catalysis",
    "Acid–base reaction", "Thermochemistry", "Spectroscopy", "Nanotechnology", "Graphene",
    # Biology & Medicine
    "DNA", "RNA", "Protein", "Cell (biology)", "Photosynthesis", "Mitochondrion",
    "Evolution", "Natural selection", "Genetics", "CRISPR", "Epigenetics", "Microbiology",
    "Virus", "Bacteria", "Immune system", "Vaccine", "Antibiotic", "Cancer", "Diabetes",
    "Cardiology", "Neuroscience", "Brain", "Neuron", "Pharmacology", "Epidemiology",
    "Anatomy", "Metabolism", "Enzyme", "Stem cell", "Ecology", "Biodiversity", "Climate change",
    # Earth, Engineering & Applied Sciences
    "Plate tectonics", "Earthquake", "Volcano", "Meteorology", "Oceanography",
    "Renewable energy", "Solar cell", "Nuclear power", "Electric motor", "Internal combustion engine",
    "Transistor", "Integrated circuit", "Telecommunications", "Optical fiber", "Robotics",
    "Aerospace engineering", "Civil engineering", "Chemical engineering", "Bioinformatics",
    # Social Sciences & Humanities
    "Macroeconomics", "Microeconomics", "Inflation", "Monetary policy", "International trade",
    "Game theory", "Sociology", "Psychology", "Cognitive psychology", "Anthropology",
    "Constitutional law", "International law", "Human rights", "Democracy", "Political science",
    "Linguistics", "Phonetics", "Syntax", "Semantics", "Philosophy of science", "Epistemology",
    "Ethics", "World history", "Industrial Revolution", "Renaissance", "Silk Road",
]

MATH_TOPICS = [
    "Mathematics", "Arithmetic", "Algebra", "Elementary algebra", "Abstract algebra",
    "Linear algebra", "Matrix (mathematics)", "Eigenvalues and eigenvectors", "Vector space",
    "Group theory", "Ring (mathematics)", "Field (mathematics)", "Galois theory",
    "Calculus", "Derivative", "Integral", "Fundamental theorem of calculus",
    "Multivariable calculus", "Vector calculus", "Real analysis", "Complex analysis",
    "Functional analysis", "Measure (mathematics)", "Differential equation",
    "Ordinary differential equation", "Partial differential equation", "Fourier transform",
    "Laplace transform", "Taylor series", "Infinite series", "Limit (mathematics)",
    "Number theory", "Prime number", "Riemann hypothesis", "Modular arithmetic",
    "Euclidean algorithm", "Fermat's Last Theorem", "Diophantine equation",
    "Geometry", "Euclidean geometry", "Non-Euclidean geometry", "Differential geometry",
    "Algebraic geometry", "Trigonometry", "Analytic geometry", "Pythagorean theorem",
    "Topology", "Metric space", "Manifold", "Knot theory", "Homology (mathematics)",
    "Combinatorics", "Graph theory", "Tree (graph theory)", "Combinatorial optimization",
    "Probability theory", "Bayes' theorem", "Normal distribution", "Central limit theorem",
    "Markov chain", "Stochastic process", "Statistics", "Regression analysis",
    "Hypothesis testing", "Information theory", "Entropy (information theory)",
    "Mathematical logic", "Set theory", "Zermelo–Fraenkel set theory", "Gödel's incompleteness theorems",
    "Category theory", "Numerical analysis", "Linear programming", "Convex optimization",
    "Chaos theory", "Fractal", "Tensor", "Quaternion", "Complex number", "Logarithm",
    "Polynomial", "Determinant", "Combinatorial game theory", "P versus NP problem",
]

CS_CODE_TOPICS = [
    # Programming Languages
    "Python (programming language)", "C (programming language)", "C++", "Rust (programming language)",
    "Go (programming language)", "Java (programming language)", "Kotlin (programming language)",
    "JavaScript", "TypeScript", "Swift (programming language)", "Dart (programming language)",
    "SQL", "HTML", "CSS", "Assembly language", "Haskell", "Ruby (programming language)", "PHP",
    # Core CS & Algorithms
    "Computer science", "Algorithm", "Data structure", "Array (data structure)", "Linked list",
    "Hash table", "Binary search tree", "B-tree", "Heap (data structure)", "Trie",
    "Sorting algorithm", "Quicksort", "Merge sort", "Binary search", "Dynamic programming",
    "Dijkstra's algorithm", "Breadth-first search", "Depth-first search", "Time complexity",
    "Big O notation", "Turing machine", "Automata theory", "Regular expression", "Lambda calculus",
    # Systems, Compilers, Databases & Networking
    "Compiler", "Interpreter (computing)", "Operating system", "Linux kernel", "Virtual memory",
    "Process (computing)", "Thread (computing)", "Concurrency (computer science)", "Deadlock",
    "File system", "Database", "Relational database", "ACID", "NoSQL", "Git", "Docker (software)",
    "Kubernetes", "Cloud computing", "Distributed computing", "Microservices",
    "Computer network", "Internet protocol suite", "TCP", "UDP", "HTTP", "HTTPS",
    "Transport Layer Security", "Domain Name System", "REST", "GraphQL", "WebSocket",
    # Security & AI Engineering
    "Cryptography", "Public-key cryptography", "RSA (cryptosystem)", "Advanced Encryption Standard",
    "Cryptographic hash function", "Digital signature", "SQL injection", "Cross-site scripting",
    "Buffer overflow", "Artificial intelligence", "Machine learning", "Deep learning",
    "Neural network (machine learning)", "Transformer (deep learning architecture)",
    "Large language model", "Backpropagation", "Gradient descent", "Reinforcement learning",
    "Computer vision", "Natural language processing", "Software engineering", "Unit testing",
    "Design pattern", "Object-oriented programming", "Functional programming", "API",
]

PROGIT_REPOS = {
    "en": ("https://github.com/progit/progit2.git", "book"),
    "ja": ("https://github.com/progit/progit2-ja.git", "book"),
    "id": ("https://github.com/progit/progit2-id.git", "book"),
    "ko": ("https://github.com/progit/progit2-ko.git", "book"),
    "zh": ("https://github.com/progit/progit2-zh.git", "book"),
    "ar": ("https://github.com/progit/progit2-ar.git", "book"),
}

ID_WIKIBOOKS_SEEDS = [
    "Biologi", "Fisika", "Kimia", "Matematika", "Pemrograman Python",
    "Pemrograman C", "Pemrograman Java", "Algoritma", "Ekonomi",
    "Hukum", "Sejarah Indonesia", "Geografi", "Sosiologi", "Astronomi",
    "Basis Data", "Jaringan Komputer", "Statistika", "Kalkulus",
]


# ---------------------------------------------------------------------------
# Network & Cleaning Helpers
# ---------------------------------------------------------------------------
def http_get_json(url: str, timeout: int = 35, retries: int = 2) -> dict:
    last_err = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as e:
            last_err = e
            time.sleep(0.8 * (attempt + 1))
    raise last_err


def hapus_dir_safe(p: Path) -> None:
    if not p.exists():
        return
    def _onexc(func, path, _exc):
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except OSError:
            pass
    shutil.rmtree(p, onexc=_onexc)


def clean_text_v4(text: str, lang: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = ikb.scrub_prose_piece(text, is_ja=(lang == "ja"))
    # Strip AsciiDoc / Wikipedia leftover formatting artifacts cleanly
    text = re.sub(r"(?m)^(?:\[\[[^\]]+\]\]|:[A-Za-z0-9_-]+:.*|\.(?=[A-Z]))$", "", text)
    text = re.sub(r"image::[^\n]+", "", text)
    text = re.sub(r"include::[^\n]+", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    # Trim dangling EOF comma/semicolon
    if text and text[-1] in (",", "、", "，", "،", ";", "("):
        text = text.rstrip(",、，،;(").rstrip()
    return text


def reconstruct_abstract(inv_idx: dict | None) -> str:
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    max_pos = 0
    for positions in inv_idx.values():
        if positions:
            m = max(positions)
            if m > max_pos:
                max_pos = m
    if max_pos > 12000:
        return ""
    words = [""] * (max_pos + 1)
    for w, positions in inv_idx.items():
        for pos in positions:
            words[pos] = w
    return " ".join(w for w in words if w).strip()


# ---------------------------------------------------------------------------
# 1. OpenAlex Multilingual Harvester (Science, Math, CS across all 6 languages)
# ---------------------------------------------------------------------------
def fetch_openalex_domain(
    out_root: Path,
    domain_tag: str,
    langs: tuple[str, ...],
    extra_filter: str,
    max_per_lang: int,
    min_year: int = 2015,
    seen_hashes: set[bytes] | None = None,
) -> dict[str, tuple[int, float]]:
    if seen_hashes is None:
        seen_hashes = set()
    summary: dict[str, tuple[int, float]] = {}

    for lang in langs:
        bucket, _ = LANG_TO_BUCKET[lang]
        out_p = out_root / bucket / f"openalex_{domain_tag}_{lang}.txt"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cursor = "*"
        kept = 0
        total_b = 0
        pages = 0
        max_pages = max(10, (max_per_lang // 150) + 6)

        with out_p.open("w", encoding="utf-8", buffering=2 * MB) as fh:
            while kept < max_per_lang and cursor and pages < max_pages:
                pages += 1
                flt = f"is_oa:true,has_abstract:true,language:{lang},publication_year:>{min_year - 1}"
                if extra_filter:
                    flt += "," + extra_filter
                params = {
                    "filter": flt,
                    "per-page": "200",
                    "cursor": cursor,
                    "select": "id,title,publication_year,primary_topic,abstract_inverted_index,language",
                }
                url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
                try:
                    data = http_get_json(url, timeout=40)
                except Exception as e:
                    print(f"    [WARN] OpenAlex {domain_tag}/{lang} p{pages}: {e}", flush=True)
                    break
                results = data.get("results") or []
                if not results:
                    break
                cursor = (data.get("meta") or {}).get("next_cursor")

                for w in results:
                    if kept >= max_per_lang:
                        break
                    title = " ".join((w.get("title") or "").split())
                    abs_txt = reconstruct_abstract(w.get("abstract_inverted_index"))
                    if not title or len(abs_txt) < 160:
                        continue
                    if any(m in title or m in abs_txt for m in OPENALEX_SPAM):
                        continue
                    yr = w.get("publication_year") or ""
                    topic = ((w.get("primary_topic") or {}).get("display_name") or domain_tag).strip()
                    body = clean_text_v4(f"# [{topic} | {lang.upper()} | {yr}]\n## {title}\n\n{abs_txt}", lang)
                    if len(body) < 160:
                        continue
                    ls = re.sub(r"^#\s*\[[^\]]+\]\s*", "", body.strip())
                    if c180.detect_lang_6(ls) != lang:
                        continue
                    dh = ikb.doc_hash(body)
                    if dh in seen_hashes:
                        continue
                    seen_hashes.add(dh)
                    rec_s = body + DOC_SEP
                    fh.write(rec_s)
                    kept += 1
                    total_b += len(rec_s.encode("utf-8"))
                time.sleep(0.12)

        if kept == 0 and out_p.exists():
            out_p.unlink()
        summary[lang] = (kept, round(total_b / MB, 2))
        print(f"  [OpenAlex/{domain_tag}] {lang:4s}: {kept:5,d} docs ({total_b/MB:5.2f} MiB)", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 2. Wikipedia 6-Language QID-Aligned Fetcher (Native Articles + 6L Bridges!)
# ---------------------------------------------------------------------------
def fetch_wiki_6lang_topic(en_title: str) -> dict[str, tuple[str, str]]:
    """Fetch EN title + its exact interlanguage links for JA/ID/KO/ZH/AR, then full plain-text extracts."""
    out: dict[str, tuple[str, str]] = {}
    # Step 1: get langlinks from en.wikipedia.org
    params = urllib.parse.urlencode({
        "action": "query",
        "titles": en_title,
        "prop": "langlinks|extracts",
        "explaintext": "1",
        "exsectionformat": "plain",
        "lllimit": "500",
        "redirects": "1",
        "format": "json",
    })
    try:
        data = http_get_json(f"https://en.wikipedia.org/w/api.php?{params}", timeout=25)
    except Exception:
        return out
    pages = (data.get("query") or {}).get("pages") or {}
    ll_map: dict[str, str] = {}
    for p in pages.values():
        if "missing" in p:
            return out
        ext = (p.get("extract") or "").strip()
        if len(ext) >= 300:
            out["en"] = (p.get("title") or en_title, ext)
        for ll in p.get("langlinks") or []:
            lg = ll.get("lang")
            if lg in ("ja", "id", "ko", "zh", "ar"):
                ll_map[lg] = ll.get("*") or ""

    # Step 2: fetch full plain-text extracts for each linked language
    for lg, local_title in ll_map.items():
        if not local_title:
            continue
        p2 = urllib.parse.urlencode({
            "action": "query",
            "titles": local_title,
            "prop": "extracts",
            "explaintext": "1",
            "exsectionformat": "plain",
            "redirects": "1",
            "format": "json",
        })
        try:
            d2 = http_get_json(f"https://{lg}.wikipedia.org/w/api.php?{p2}", timeout=25)
            for pg in ((d2.get("query") or {}).get("pages") or {}).values():
                ext = (pg.get("extract") or "").strip()
                if len(ext) >= 220:
                    out[lg] = (pg.get("title") or local_title, ext)
        except Exception:
            pass
    return out


def build_wiki_6lang_domain(
    out_root: Path,
    domain_tag: str,
    topics: list[str],
    seen_hashes: set[bytes],
) -> dict[str, tuple[int, float]]:
    print(f"  [Wiki-6L/{domain_tag}] Fetching {len(topics)} QID-aligned topics across EN/JA/ID/KO/ZH/AR...", flush=True)
    fhs: dict[str, object] = {}
    counts = collections.Counter()
    nbytes = collections.Counter()

    for lg, (bucket, _) in LANG_TO_BUCKET.items():
        p = out_root / bucket / f"wiki_{domain_tag}_{lg}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        fhs[lg] = p.open("w", encoding="utf-8", buffering=2 * MB)

    mix_p = out_root / "mixed" / f"wiki_{domain_tag}_parallel_6lang.txt"
    mix_p.parent.mkdir(parents=True, exist_ok=True)
    mix_fh = mix_p.open("w", encoding="utf-8", buffering=2 * MB)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(fetch_wiki_6lang_topic, t) for t in topics]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    bundle = fut.result()
                except Exception:
                    continue
                if not bundle:
                    continue

                cleaned_bundle: dict[str, tuple[str, str]] = {}
                for lg, (title, raw_ext) in bundle.items():
                    # Cut off trailing References / See also / External links boilerplate sections cleanly
                    ext = re.split(
                        r"\n(?:==+\s*)?(?:See also|References|External links|Further reading|Notes|"
                        r"関連項目|脚注|参考文献|外部リンク|Lihat pula|Referensi|Pranala luar|"
                        r"같이 보기|각주|참고 문헌|외부 링크|参见|参考文献|外部链接|参考资料|"
                        r"انظر أيضًا|المراجع|وصلات خارجية|مراجع)(?:\s*==+)?\s*\n",
                        raw_ext,
                        maxsplit=1,
                        flags=re.I,
                    )[0]
                    txt = clean_text_v4(f"# [{domain_tag.upper()} | {lg.upper()}] {title}\n\n{ext}", lg)
                    if len(txt) < 250:
                        continue
                    ls = re.sub(r"^#\s*\[[^\]]+\]\s*", "", txt.strip())
                    if c180.detect_lang_6(ls) != lg:
                        continue
                    cleaned_bundle[lg] = (title, txt)

                    # Emit full native article into language bucket
                    dh = ikb.doc_hash(txt)
                    if dh not in seen_hashes:
                        seen_hashes.add(dh)
                        rec_s = txt + DOC_SEP
                        fhs[lg].write(rec_s)
                        counts[lg] += 1
                        nbytes[lg] += len(rec_s.encode("utf-8"))

                # P2.05: Emit compact 6-language COMPARABLE Wikipedia bridge (rotated opening lang, NO false <|translate|>)
                if "en" in cleaned_bundle and len(cleaned_bundle) >= 4:
                    lead_by_lang = {}
                    for lg in LANGS_6:
                        if lg not in cleaned_bundle:
                            continue
                        title, full_txt = cleaned_bundle[lg]
                        body_only = re.sub(r"^#\s*\[[^\]]+\]\s*[^\n]*\n+", "", full_txt).strip()
                        lead = " ".join(body_only[:1800].split())
                        m_end = list(re.finditer(r"[.!?。！？؟](?:\s|$)", lead))
                        if m_end and m_end[-1].end() > 160:
                            lead = lead[: m_end[-1].end()].strip()
                        if len(lead) < 100:
                            continue
                        lead_by_lang[lg] = f"{title}: {lead}"
                    if len(lead_by_lang) >= 4:
                        import random as _rnd
                        order = rotate_interleaved_order(lead_by_lang.keys(), _rnd.Random(topic))
                        pdoc = render_interleaved(lead_by_lang, order, task="comparable")
                        dh = ikb.doc_hash(pdoc)
                        if dh not in seen_hashes:
                            seen_hashes.add(dh)
                            rec_s = pdoc + DOC_SEP
                            mix_fh.write(rec_s)
                            counts["mixed"] += 1
                            nbytes["mixed"] += len(rec_s.encode("utf-8"))
    finally:
        for fh in fhs.values():
            fh.close()
        mix_fh.close()

    for lg in list(LANGS_6) + ["mixed"]:
        print(f"    [Wiki-6L/{domain_tag}] {lg:6s}: {counts[lg]:4d} docs ({nbytes[lg]/MB:5.2f} MiB)", flush=True)
    return {lg: (counts[lg], round(nbytes[lg] / MB, 2)) for lg in list(LANGS_6) + ["mixed"]}


# ---------------------------------------------------------------------------
# 3. Pro Git 2nd Edition Official 6-Language Human Technical Book & Bridges!
# ---------------------------------------------------------------------------
def build_progit_6lang(out_root: Path, seen_hashes: set[bytes]) -> dict[str, tuple[int, float]]:
    print("  [ProGit-6L] Cloning official Pro Git 2nd Edition human translations in ALL 6 languages...", flush=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="progit6l_"))
    counts = collections.Counter()
    nbytes = collections.Counter()
    sections_by_key: dict[str, dict[str, str]] = collections.defaultdict(dict)

    try:
        for lg, (url, sub) in PROGIT_REPOS.items():
            repo_dir = tmp_root / f"progit2_{lg}"
            try:
                subprocess.run(
                    ["git", "-c", "safe.directory=*", "-c", "core.longpaths=true",
                     "clone", "--depth", "1", "--single-branch", url, str(repo_dir)],
                    check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180,
                )
            except Exception as e:
                print(f"    [WARN] ProGit {lg} clone failed: {e}", flush=True)
                continue

            book_dir = repo_dir / sub
            if not book_dir.exists():
                book_dir = repo_dir

            bucket, _ = LANG_TO_BUCKET[lg]
            out_p = out_root / bucket / f"progit2_official_{lg}.txt"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w", encoding="utf-8", buffering=2 * MB) as fh:
                for asc in sorted(book_dir.rglob("*.asc")):
                    if "images" in asc.parts or asc.stat().st_size < 300:
                        continue
                    rel = asc.relative_to(book_dir).as_posix()
                    raw = asc.read_text(encoding="utf-8", errors="ignore")
                    # Convert AsciiDoc headings & source blocks cleanly to standard Markdown
                    txt = re.sub(r"(?m)^====\s+", "#### ", raw)
                    txt = re.sub(r"(?m)^===\s+", "### ", txt)
                    txt = re.sub(r"(?m)^==\s+", "## ", txt)
                    txt = re.sub(r"(?m)^=\s+", "# ", txt)
                    txt = re.sub(r"(?m)^\[source(?:,([^\]]+))?\]\s*\n----\s*\n([\s\S]*?)\n----", lambda m: f"```{(m.group(1) or '').strip()}\n{m.group(2)}\n```", txt)
                    txt = re.sub(r"(?m)^----\s*$", "```", txt)
                    txt = re.sub(r"(?m)^(?:\[\[[^\]]+\]\]|\[NOTE\]|\[TIP\]|\[WARNING\]|\[IMPORTANT\]|\[CAUTION\]|====\s*|\+\s*)$", "", txt)
                    txt = re.sub(r"\(\(\([^)]+\)\)\)", "", txt)  # Strip AsciiDoc index terms (((...)))
                    txt = clean_text_v4(f"# [Pro Git 2nd Ed | {lg.upper()}] {rel}\n\n{txt}", lg)
                    if len(txt) < 250:
                        continue
                    # Close any odd code fence from AsciiDoc conversion
                    if "```" in txt and len(re.findall(r"(?m)^\s*```", txt)) % 2 == 1:
                        txt = txt + "\n```"
                    ls = re.sub(r"^#\s*\[[^\]]+\]\s*", "", txt.strip())
                    if c180.detect_lang_6(ls) != lg:
                        continue
                    # Store aligned chapter/section key for 6-language parallel bridge!
                    m_sec = re.search(r"(\d{2}-[^/]+/sections/[^/]+\.asc)", rel)
                    if m_sec:
                        sections_by_key[m_sec.group(1)][lg] = txt

                    dh = ikb.doc_hash(txt)
                    if dh not in seen_hashes:
                        seen_hashes.add(dh)
                        rec_s = txt + DOC_SEP
                        fh.write(rec_s)
                        counts[lg] += 1
                        nbytes[lg] += len(rec_s.encode("utf-8"))

            print(f"    [ProGit-6L] {lg:4s}: {counts[lg]:4d} sections ({nbytes[lg]/MB:5.2f} MiB)", flush=True)

        # Build 6-language aligned Pro Git <|translate|> technical bridges!
        mix_p = out_root / "mixed" / "progit2_parallel_6lang.txt"
        mix_p.parent.mkdir(parents=True, exist_ok=True)
        with mix_p.open("w", encoding="utf-8", buffering=2 * MB) as mfh:
            for skey in sorted(sections_by_key.keys()):
                by_lg = sections_by_key[skey]
                if "en" not in by_lg or len(by_lg) < 3:
                    continue
                parts = []
                for lg in LANGS_6:
                    if lg not in by_lg:
                        continue
                    body_only = re.sub(r"^#\s*\[[^\]]+\]\s*[^\n]*\n+", "", by_lg[lg]).strip()
                    body_nf = re.sub(r"```[\s\S]*?```", "", body_only)
                    compact = " ".join(body_nf[:1600].split())
                    m_end = list(re.finditer(r"[.!?。！？؟](?:\s|$)", compact))
                    if m_end and m_end[-1].end() > 140:
                        compact = compact[: m_end[-1].end()].strip()
                    if len(compact) < 100:
                        continue
                    _, tag = LANG_TO_BUCKET[lg]
                    pref = tag if not parts else f"<|translate|>{tag}"
                    parts.append(f"{pref}\n[ProGit/{skey}] {compact}")
                if len(parts) >= 3:
                    pdoc = "\n".join(parts)
                    dh = ikb.doc_hash(pdoc)
                    if dh not in seen_hashes:
                        seen_hashes.add(dh)
                        rec_s = pdoc + DOC_SEP
                        mfh.write(rec_s)
                        counts["mixed"] += 1
                        nbytes["mixed"] += len(rec_s.encode("utf-8"))
        print(f"    [ProGit-6L] mixed: {counts['mixed']:4d} aligned 6-lang technical bridges ({nbytes['mixed']/MB:5.2f} MiB)", flush=True)
    finally:
        hapus_dir_safe(tmp_root)

    return {lg: (counts[lg], round(nbytes[lg] / MB, 2)) for lg in list(LANGS_6) + ["mixed"]}


# ---------------------------------------------------------------------------
# 4. Indonesian Wikibooks Full Textbooks -> corpus_128k_natural/indonesian/
# ---------------------------------------------------------------------------
def fetch_id_wikibooks(out_path: Path, seen_hashes: set[bytes]) -> tuple[int, float]:
    print("  [Wikibooks-ID] Fetching full multi-chapter Indonesian STEM/CS/Math/Social textbooks...", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    total_b = 0
    with out_path.open("w", encoding="utf-8", buffering=2 * MB) as fh:
        for root_title in ID_WIKIBOOKS_SEEDS:
            # List all subpages of the textbook
            params = urllib.parse.urlencode({
                "action": "query",
                "list": "allpages",
                "apprefix": root_title + "/",
                "aplimit": "120",
                "format": "json",
            })
            try:
                d = http_get_json(f"https://id.wikibooks.org/w/api.php?{params}", timeout=25)
            except Exception:
                continue
            pages = [root_title] + [p["title"] for p in (d.get("query") or {}).get("allpages") or []]
            chapters: list[str] = []
            for i in range(0, min(len(pages), 80), 10):
                batch = pages[i : i + 10]
                p2 = urllib.parse.urlencode({
                    "action": "query",
                    "titles": "|".join(batch),
                    "prop": "extracts",
                    "explaintext": "1",
                    "format": "json",
                })
                try:
                    d2 = http_get_json(f"https://id.wikibooks.org/w/api.php?{p2}", timeout=25)
                except Exception:
                    continue
                for pg in ((d2.get("query") or {}).get("pages") or {}).values():
                    ext = (pg.get("extract") or "").strip()
                    if len(ext) >= 200:
                        chapters.append(f"## {pg.get('title', '')}\n\n{ext}")
            if not chapters:
                continue
            full_book = clean_text_v4(f"# [Wikibooks ID Textbook] {root_title}\n\n" + "\n\n".join(chapters), "id")
            if len(full_book) < 1500:
                continue
            ls = re.sub(r"^#\s*\[[^\]]+\]\s*", "", full_book.strip())
            if c180.detect_lang_6(ls) != "id":
                continue
            dh = ikb.doc_hash(full_book)
            if dh in seen_hashes:
                continue
            seen_hashes.add(dh)
            rec_s = full_book + DOC_SEP
            fh.write(rec_s)
            kept += 1
            total_b += len(rec_s.encode("utf-8"))
    if kept == 0 and out_path.exists():
        out_path.unlink()
    print(f"  [Wikibooks-ID] Emitted {kept} full Indonesian textbooks ({total_b/MB:.2f} MiB) -> {out_path}", flush=True)
    return kept, round(total_b / MB, 2)


def main() -> int:
    t0 = time.time()
    fresh_root = Path(r"D:\transformer_175b_data\fresh_2026_corpus")
    sci_root = fresh_root / "science_6lang"
    math_root = fresh_root / "math_6lang"
    code_root = fresh_root / "code_docs_6lang"
    wb_id_path = Path(r"D:\transformer_175b_data\corpus_128k_natural\indonesian\wikibooks_id_uncut_textbooks.txt")

    print("=== FASE 3: CLOSING ALL DOMAIN x 6-LANGUAGE GAPS (ZERO DISTILLATION) ===", flush=True)
    seen_hashes: set[bytes] = set()
    # Seed exact doc hashes from existing fresh_2026_corpus
    for fp in sorted(fresh_root.rglob("*.txt")):
        if any(str(fp).startswith(str(x)) for x in (sci_root, math_root, code_root)):
            continue
        for doc in ds.iter_docs_streaming(fp):
            seen_hashes.add(ikb.doc_hash(doc))
    print(f"  [SEED] Loaded {len(seen_hashes):,} existing doc hashes from fresh_2026_corpus", flush=True)

    for d in (sci_root, math_root, code_root):
        if d.exists():
            hapus_dir_safe(d)
        d.mkdir(parents=True, exist_ok=True)

    report = {}

    # 1. Science & Academic (6 languages: OpenAlex + Wikipedia STEM/Social/Humanities)
    print("\n--- [1/4] SCIENCE & ACADEMIC (6 LANGUAGES) ---", flush=True)
    report["science_openalex"] = fetch_openalex_domain(
        sci_root, "science", ("ja", "id", "ko", "zh", "ar", "en"),
        extra_filter="", max_per_lang=2200, min_year=2016, seen_hashes=seen_hashes,
    )
    report["science_wiki6l"] = build_wiki_6lang_domain(sci_root, "science", SCIENCE_TOPICS, seen_hashes)

    # 2. Mathematics (6 languages: OpenAlex Math + Wikipedia Math)
    print("\n--- [2/4] MATHEMATICS (6 LANGUAGES) ---", flush=True)
    report["math_openalex"] = fetch_openalex_domain(
        math_root, "math", ("ja", "id", "ko", "zh", "ar", "en"),
        extra_filter="primary_topic.field.id:fields/26", max_per_lang=1200, min_year=2012, seen_hashes=seen_hashes,
    )
    report["math_wiki6l"] = build_wiki_6lang_domain(math_root, "math", MATH_TOPICS, seen_hashes)

    # 3. Code & Tech Docs (6 languages: Official Pro Git 6L + Wikipedia CS/Code + OpenAlex CS)
    print("\n--- [3/4] CODE & TECH DOCS (6 LANGUAGES) ---", flush=True)
    report["code_progit6l"] = build_progit_6lang(code_root, seen_hashes)
    report["code_wiki6l"] = build_wiki_6lang_domain(code_root, "cs_code", CS_CODE_TOPICS, seen_hashes)
    report["code_openalex"] = fetch_openalex_domain(
        code_root, "cs", ("ja", "id", "ko", "zh", "ar", "en"),
        extra_filter="primary_topic.field.id:fields/17", max_per_lang=1200, min_year=2015, seen_hashes=seen_hashes,
    )

    # 4. Indonesian Wikibooks 128K Boost
    print("\n--- [4/4] INDONESIAN WIKIBOOKS 128K BOOST ---", flush=True)
    report["wikibooks_id"] = fetch_id_wikibooks(wb_id_path, seen_hashes)

    report["elapsed_sec"] = round(time.time() - t0, 1)
    report["disk_d_free_gb"] = round(shutil.disk_usage("D:\\").free / (1024**3), 2)
    rep_p = Path(r"D:\transformer_175b_data\.tmp\fill_domain_6lang_report.json")
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== FASE 3 COMPLETE in {report['elapsed_sec']}s | Disk D free: {report['disk_d_free_gb']} GB ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
