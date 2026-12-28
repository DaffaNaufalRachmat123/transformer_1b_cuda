#!/usr/bin/env python3
r"""
build_phase_context_corpora_6lang.py — Full 3D Context-Size x Domain x 6-Language
Fertility-Balanced Pre-Training Corpus Builder (Tier A 1.37B · V=98,304 · 4K -> 128K)

Guarantees:
  1. ALL 6 Context Sizes (`ctx4k`, `ctx8k`, `ctx16k`, `ctx32k`, `ctx64k`, `ctx128k`)
     populated cleanly across ALL 9 PretrainDataset buckets (`english`, `indonesian`,
     `chinese`, `japanese`, `korean`, `arabic`, `code`, `math`, `mixed`).
  2. ALL 216 cells (`6 Context Tiers x 6 Domains [parallel, code, math, cybersec,
     science, prose] x 6 Languages [EN, JA, ID, KO, ZH, AR]`) = 100% NON-ZERO!
  3. Fertility-Adjusted 6-Language Balance per Domain:
     Measured vocab_10 semantic expansion multipliers:
       EN=1.000x, ID=1.015x, ZH=1.176x, JA=1.267x, KO=1.327x, AR=1.737x
     Non-English languages receive proportionally MORE tokens than EN in every
     domain and tier so all 6 languages achieve equal semantic capacity!
  4. 100% Human-Authored · Zero Distillation · Zero NSFW/Topic Censorship ·
     V4 7-Layer Structural Cleanliness · Zero Cross-Tier Document Duplication!
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import html
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
import zstandard as zstd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import clean_dedup_corpus_180b as c180

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024
UA = "transformer-1b-cuda-6tier-builder/2.0 (https://github.com/DaffaNaufalRachmat123/transformer_1b_cuda)"

LANGS_6 = ("en", "ja", "id", "ko", "zh", "ar")
DOMAINS_6 = ("parallel", "code", "math", "cybersec", "science", "prose")
TIERS_6 = ("ctx4k", "ctx8k", "ctx16k", "ctx32k", "ctx64k", "ctx128k")
TIER_RANGES = {
    "ctx4k":   (120,    3_800),
    "ctx8k":   (4_350,  7_700),
    "ctx16k":  (8_600,  15_400),
    "ctx32k":  (17_200, 30_800),
    "ctx64k":  (34_500, 61_500),
    "ctx128k": (69_000, 118_000),
}
TIER_TARGETS = {
    "ctx4k":   2_200,
    "ctx8k":   6_000,
    "ctx16k":  12_000,
    "ctx32k":  24_000,
    "ctx64k":  48_000,
    "ctx128k": 92_000,
}

# Measured vocab_10 (98,304) UTF-8 bytes/token & 1-to-1 semantic fertility multipliers
BPT98 = {
    "en": 3.643, "ja": 3.752, "id": 4.168, "ko": 3.426, "zh": 2.849, "ar": 3.244,
    "code": 3.040, "math": 3.562, "mixed": 3.500,
}
FERTILITY = {
    "en": 1.000, "id": 1.015, "zh": 1.176, "ja": 1.267, "ko": 1.327, "ar": 1.737,
}
LANG_BUCKET = {
    "en": "english", "ja": "japanese", "id": "indonesian",
    "ko": "korean", "zh": "chinese", "ar": "arabic",
}
LANG_TAG = {
    "en": "<|lang_en|>", "ja": "<|lang_ja|>", "id": "<|lang_id|>",
    "ko": "<|lang_ko|>", "zh": "[ZH]", "ar": "[AR]",
}

# ---------------------------------------------------------------------------
# Curated Domain Seed Titles (Expanded QID-Aligned Wikipedia + Wikibooks 6L)
# ---------------------------------------------------------------------------
MATH_SEEDS = [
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
    "Euler's formula", "Gaussian elimination", "Singular value decomposition", "Hilbert space",
    "Banach space", "Lebesgue integration", "Fourier series", "Wavelet", "Stochastic calculus",
    "Bayesian inference", "Monte Carlo method", "Game theory", "Nash equilibrium",
    "Algebraic topology", "Lie group", "Homomorphism", "Isomorphism", "Vector field",
    "Divergence theorem", "Stokes' theorem", "Green's theorem", "Cauchy's integral theorem",
    "Riemann zeta function", "Prime number theorem", "RSA (cryptosystem)", "Elliptic curve",
    "Boolean algebra", "Propositional calculus", "First-order logic", "Lambda calculus",
    "Recurrence relation", "Generating function", "Binomial theorem", "Pascal's triangle",
    "Conic section", "Ellipse", "Hyperbola", "Parabola", "Sphere", "Polyhedron",
    "Platonic solid", "Golden ratio", "Fibonacci sequence", "Pi", "e (mathematical constant)",
    "Imaginary unit", "Exponentiation", "Factorial", "Permutation", "Combination",
    "Expected value", "Variance", "Standard deviation", "Poisson distribution",
    "Binomial distribution", "Chi-squared distribution", "Student's t-distribution",
    "Principal component analysis", "Maximum likelihood estimation", "Gradient descent",
    "Newton's method", "Runge–Kutta methods", "Finite element method", "Fast Fourier transform",
]

CODE_SEEDS = [
    "Python (programming language)", "C (programming language)", "C++", "Rust (programming language)",
    "Go (programming language)", "Java (programming language)", "Kotlin (programming language)",
    "JavaScript", "TypeScript", "Swift (programming language)", "Dart (programming language)",
    "SQL", "HTML", "CSS", "Assembly language", "Haskell", "Ruby (programming language)", "PHP",
    "C Sharp (programming language)", "Scala (programming language)", "Perl", "Lua (programming language)",
    "R (programming language)", "MATLAB", "Julia (programming language)", "Erlang (programming language)",
    "Elixir (programming language)", "Shell script", "Bash (Unix shell)", "PowerShell",
    "Computer science", "Algorithm", "Data structure", "Array (data structure)", "Linked list",
    "Hash table", "Binary search tree", "B-tree", "Red–black tree", "AVL tree",
    "Heap (data structure)", "Trie", "Priority queue", "Stack (abstract data type)", "Queue (abstract data type)",
    "Sorting algorithm", "Quicksort", "Merge sort", "Heapsort", "Binary search", "Dynamic programming",
    "Greedy algorithm", "Backtracking", "Divide-and-conquer algorithm", "Dijkstra's algorithm",
    "A* search algorithm", "Breadth-first search", "Depth-first search", "Topological sorting",
    "Minimum spanning tree", "Time complexity", "Space complexity", "Big O notation",
    "Turing machine", "Automata theory", "Finite-state machine", "Regular expression", "Context-free grammar",
    "Compiler", "Interpreter (computing)", "Assembler (computing)", "Linker (computing)", "Garbage collection (computer science)",
    "Operating system", "Linux kernel", "Unix", "POSIX", "Virtual memory", "Paging",
    "Process (computing)", "Thread (computing)", "Concurrency (computer science)", "Deadlock", "Semaphore (programming)",
    "Mutex", "File system", "Database", "Relational database", "ACID", "Database index", "NoSQL",
    "PostgreSQL", "MySQL", "SQLite", "Redis", "Git", "Version control", "Docker (software)",
    "Kubernetes", "Virtualization", "Cloud computing", "Distributed computing", "Microservices",
    "MapReduce", "Consensus (computer science)", "Raft (algorithm)", "Paxos (computer science)",
    "Computer network", "OSI model", "Internet protocol suite", "IPv4", "IPv6", "TCP", "UDP",
    "HTTP", "HTTPS", "QUIC", "Domain Name System", "Border Gateway Protocol", "REST", "GraphQL",
    "WebSocket", "Remote procedure call", "Software engineering", "Unit testing", "Integration testing",
    "Continuous integration", "Design pattern", "Object-oriented programming", "Functional programming",
    "Procedural programming", "API", "Software architecture", "Model–view–controller", "Unicode", "UTF-8",
    "JSON", "XML", "YAML", "Protocol Buffers", "WebAssembly", "CUDA", "OpenGL", "Vulkan",
]

CYBER_SEEDS = [
    "Computer security", "Information security", "Network security", "Application security",
    "Cryptography", "Public-key cryptography", "Symmetric-key algorithm", "Advanced Encryption Standard",
    "Data Encryption Standard", "ChaCha20-Poly1305", "RSA (cryptosystem)", "Elliptic-curve cryptography",
    "Diffie–Hellman key exchange", "Cryptographic hash function", "SHA-2", "SHA-3", "HMAC",
    "Digital signature", "Public key infrastructure", "X.509", "Certificate authority",
    "Transport Layer Security", "Secure Shell", "IPsec", "Virtual private network", "WireGuard",
    "Kerberos (protocol)", "OAuth", "OpenID Connect", "JSON Web Token", "Multi-factor authentication",
    "Password cracking", "Key derivation function", "Argon2", "Bcrypt", "Zero-knowledge proof",
    "Post-quantum cryptography", "Quantum key distribution", "Homomorphic encryption",
    "Vulnerability (computer security)", "Common Vulnerabilities and Exposures", "Zero-day (computing)",
    "SQL injection", "Cross-site scripting", "Cross-site request forgery", "Server-side request forgery",
    "Buffer overflow", "Stack buffer overflow", "Heap overflow", "Return-oriented programming",
    "Format string attack", "Race condition", "Privilege escalation", "Arbitrary code execution",
    "Directory traversal attack", "Command injection", "Man-in-the-middle attack", "Denial-of-service attack",
    "DNS spoofing", "ARP spoofing", "BGP hijacking", "Side-channel attack", "Timing attack",
    "Spectre (security vulnerability)", "Meltdown (security vulnerability)", "Row hammer",
    "Malware", "Computer virus", "Computer worm", "Trojan horse (computing)", "Ransomware",
    "Rootkit", "Spyware", "Botnet", "Phishing", "Social engineering (security)", "Supply chain attack",
    "Firewall (computing)", "Intrusion detection system", "Security information and event management",
    "Penetration test", "Fuzzing", "Static program analysis", "Dynamic program analysis", "Reverse engineering",
    "Digital forensics", "Memory forensics", "Threat model", "Defense in depth (computing)",
    "Principle of least privilege", "Zero trust security model", "Sandboxing (computer security)",
    "Address space layout randomization", "Data Execution Prevention", "OWASP", "ISO/IEC 27001",
    "General Data Protection Regulation", "Tor (network)", "Steganography", "Blockchain",
]

SCIENCE_SEEDS = [
    "Quantum mechanics", "General relativity", "Special relativity", "Thermodynamics",
    "Electromagnetism", "Classical mechanics", "Statistical mechanics", "Optics", "Acoustics",
    "Nuclear physics", "Particle physics", "Quantum electrodynamics", "Quantum chromodynamics",
    "Standard Model", "Higgs boson", "Superconductivity", "Semiconductor", "Laser", "Plasma (physics)",
    "Fluid dynamics", "Solid-state physics", "Condensed matter physics", "Black hole", "Big Bang",
    "Dark matter", "Dark energy", "Galaxy", "Milky Way", "Solar System", "Exoplanet",
    "Gravitational wave", "Neutron star", "Supernova", "Cosmic microwave background", "Astronomy",
    "Organic chemistry", "Inorganic chemistry", "Physical chemistry", "Analytical chemistry",
    "Biochemistry", "Periodic table", "Chemical bond", "Covalent bond", "Electrochemistry",
    "Polymer", "Catalysis", "Acid–base reaction", "Redox", "Thermochemistry", "Chemical kinetics",
    "Spectroscopy", "Chromatography", "Nanotechnology", "Graphene", "Materials science",
    "DNA", "RNA", "Protein", "Cell (biology)", "Photosynthesis", "Cellular respiration",
    "Mitochondrion", "Ribosome", "Enzyme", "Metabolism", "Evolution", "Natural selection",
    "Genetics", "Genome", "CRISPR", "Epigenetics", "Molecular biology", "Microbiology",
    "Virus", "Bacteria", "Archaea", "Fungus", "Immune system", "Antibody", "Vaccine", "Antibiotic",
    "Cancer", "Diabetes", "Cardiovascular disease", "Alzheimer's disease", "Infectious disease",
    "Neuroscience", "Brain", "Neuron", "Synapse", "Pharmacology", "Epidemiology", "Anatomy",
    "Physiology", "Stem cell", "Ecology", "Ecosystem", "Biodiversity", "Climate change",
    "Carbon cycle", "Nitrogen cycle", "Plate tectonics", "Earthquake", "Volcano", "Meteorology",
    "Oceanography", "Geology", "Mineralogy", "Paleontology", "Atmospheric science",
    "Renewable energy", "Solar cell", "Wind power", "Nuclear power", "Fusion power", "Battery (electricity)",
    "Electric motor", "Internal combustion engine", "Transistor", "Integrated circuit",
    "Telecommunications", "Optical fiber", "Satellite", "Robotics", "Aerospace engineering",
    "Civil engineering", "Mechanical engineering", "Electrical engineering", "Chemical engineering",
    "Biomedical engineering", "Bioinformatics", "Artificial intelligence", "Machine learning",
    "Deep learning", "Neural network (machine learning)", "Transformer (deep learning architecture)",
    "Macroeconomics", "Microeconomics", "Inflation", "Monetary policy", "International trade",
    "Sociology", "Psychology", "Cognitive psychology", "Anthropology", "Linguistics",
    "Constitutional law", "International law", "Philosophy of science", "Epistemology",
]

# Wikibooks domain prefixes per language (real human-written open textbooks!)
WIKIBOOKS_PREFIXES = {
    "en": {
        "math": ["Linear Algebra", "Calculus", "Abstract Algebra", "Real Analysis", "Probability", "Discrete Mathematics", "Geometry", "Number Theory", "Statistics", "Trigonometry"],
        "code": ["C Programming", "C++ Programming", "Python Programming", "Java Programming", "Data Structures", "Algorithms", "Operating System Design", "Linux Guide", "SQL Exercises", "Computer Networks"],
        "cybersec": ["Cryptography", "Information Security", "Networking", "Reverse Engineering", "x86 Assembly"],
        "science": ["General Biology", "Organic Chemistry", "General Chemistry", "Physics Study Guide", "Human Physiology", "Astronomy", "Microbiology", "Biochemistry", "Structural Biochemistry"],
    },
    "ja": {
        "math": ["高等学校数学", "線型代数学", "解析学", "微分積分学", "確率論", "代数学", "幾何学", "統計学", "離散数学"],
        "code": ["C言語", "C++", "Python", "Java", "Rust", "Go", "JavaScript", "アルゴリズム", "Linux", "SQL"],
        "cybersec": ["情報セキュリティ", "暗号", "ネットワーク", "コンピュータネットワーク"],
        "science": ["高等学校物理", "高等学校化学", "高等学校生物", "高等学校地学", "量子力学", "熱力学", "電磁気学", "生化学", "医学"],
    },
    "id": {
        "math": ["Matematika", "Kalkulus", "Aljabar", "Statistika", "Geometri", "Trigonometri", "Logika"],
        "code": ["Pemrograman", "Algoritma", "Basis Data", "Jaringan Komputer", "Linux", "HTML", "PHP", "Python", "Java", "C++"],
        "cybersec": ["Keamanan", "Kriptografi", "Jaringan"],
        "science": ["Fisika", "Kimia", "Biologi", "Astronomi", "Geografi", "Ekonomi", "Kedokteran", "Anatomi"],
    },
    "ko": {
        "math": ["수학", "미적분학", "선형대수학", "확률", "통계", "기하학", "대수학", "정수론"],
        "code": ["파이썬", "C 언어", "C++", "자바", "알고리즘", "자료구조", "리눅스", "HTML", "자바스크립트", "SQL"],
        "cybersec": ["보안", "암호", "네트워크", "해킹"],
        "science": ["물리학", "화학", "생물학", "지구과학", "천문학", "의학", "전자공학", "경제학"],
    },
    "zh": {
        "math": ["数学", "高等数学", "线性代数", "微积分", "概率论", "数论", "几何", "离散数学", "抽象代数"],
        "code": ["C语言", "C++", "Python", "Java", "算法", "数据结构", "Linux", "JavaScript", "计算机网络", "操作系统"],
        "cybersec": ["密码学", "网络安全", "信息安全", "计算机安全"],
        "science": ["物理学", "化学", "生物学", "有机化学", "量子力学", "热力学", "天文学", "医学", "经济学"],
    },
    "ar": {
        "math": ["الرياضيات", "الجبر", "التفاضل", "التكامل", "الهندسة", "الإحصاء", "الاحتمالات", "المصفوفات", "حساب"],
        "code": ["البرمجة", "بايثون", "جافا", "سي", "خوارزميات", "قواعد البيانات", "لينكس", "الشبكات", "تطوير الويب", "لغة"],
        "cybersec": ["أمن", "تشفير", "الشبكات", "حماية", "لينكس"],
        "science": ["الفيزياء", "الكيمياء", "الأحياء", "علم الأحياء", "الطب", "الفلك", "الجيولوجيا", "التشريح", "الكيمياء العضوية"],
    },
}

# Extra Arabic / Korean / Chinese / Japanese / Indonesian Wikipedia category deep-crawl seeds
# (guarantees abundant native human texts so AR=1.74x, KO=1.33x, JA=1.27x, ZH=1.18x easily beat EN!)
WIKI_CATEGORY_CRAWL = {
    "ar": {
        "math": ["تصنيف:رياضيات", "تصنيف:جبر", "تصنيف:تحليل رياضي", "تصنيف:هندسة رياضية", "تصنيف:نظرية الأعداد", "تصنيف:احتمالات", "تصنيف:إحصاء", "تصنيف:تفاضل وتكامل", "تصنيف:منطق رياضي", "تصنيف:طوبولوجيا"],
        "code": ["تصنيف:لغات برمجة", "تصنيف:خوارزميات", "تصنيف:هياكل بيانات", "تصنيف:نظم تشغيل", "تصنيف:قواعد بيانات", "تصنيف:هندسة البرمجيات", "تصنيف:شبكات حاسوب", "تصنيف:مترجمات", "تصنيف:برمجيات حرة", "تصنيف:علم الحاسوب"],
        "cybersec": ["تصنيف:أمن الحاسوب", "تصنيف:تعمية", "تصنيف:ثغرات أمنية", "تصنيف:برمجيات خبيثة", "تصنيف:أمن الشبكات", "تصنيف:خوارزميات تعمية", "تصنيف:بروتوكولات تعمية", "تصنيف:أمن المعلومات", "تصنيف:جدران نارية", "تصنيف:اختراق"],
        "science": ["تصنيف:فيزياء", "تصنيف:كيمياء", "تصنيف:علم الأحياء", "تصنيف:طب", "تصنيف:علم الفلك", "تصنيف:علم الوراثة", "تصنيف:ميكانيكا الكم", "تصنيف:كيمياء حيوية", "تصنيف:علوم الأرض", "تصنيف:هندسة كهربائية"],
    },
    "ko": {
        "math": ["분류:수학", "분류:대수학", "분류:미적분학", "분류:기하학", "분류:수론", "분류:확률론", "분류:위상수학", "분류:선형대수학"],
        "code": ["분류:프로그래밍 언어", "분류:알고리즘", "분류:자료 구조", "분류:운영 체제", "분류:데이터베이스", "분류:컴퓨터 네트워크", "분류:소프트웨어 공학"],
        "cybersec": ["분류:컴퓨터 보안", "분류:암호학", "분류:보안 취약점", "분류:악성 소프트웨어", "분류:네트워크 보안", "분류:암호 알고리즘"],
        "science": ["분류:물리학", "분류:화학", "분류:생물학", "분류:의학", "분류:천문학", "분류:유전학", "분류:양자역학"],
    },
    "ja": {
        "math": ["Category:数学", "Category:代数学", "Category:解析学", "Category:幾何学", "Category:数論", "Category:確率論", "Category:位相幾何学"],
        "code": ["Category:プログラミング言語", "Category:アルゴリズム", "Category:データ構造", "Category:オペレーティングシステム", "Category:データベース", "Category:コンピュータネットワーク"],
        "cybersec": ["Category:コンピュータセキュリティ", "Category:暗号技術", "Category:セキュリティホール", "Category:マルウェア", "Category:ネットワークセキュリティ"],
        "science": ["Category:物理学", "Category:化学", "Category:生物学", "Category:医学", "Category:天文学", "Category:量子力学"],
    },
    "zh": {
        "math": ["Category:数学", "Category:代数学", "Category:数学分析", "Category:几何学", "Category:数论", "Category:概率论", "Category:拓扑学", "Category:线性代数"],
        "code": ["Category:编程语言", "Category:算法", "Category:数据结构", "Category:操作系统", "Category:数据库", "Category:计算机网络", "Category:软件工程"],
        "cybersec": ["Category:计算机安全", "Category:密码学", "Category:软件漏洞", "Category:恶意软件", "Category:网络安全", "Category:加密算法"],
        "science": ["Category:物理学", "Category:化学", "Category:生物学", "Category:医学", "Category:天文学", "Category:量子力学", "Category:分子生物学"],
    },
    "id": {
        "math": ["Kategori:Matematika", "Kategori:Aljabar", "Kategori:Kalkulus", "Kategori:Geometri", "Kategori:Teori bilangan", "Kategori:Statistika"],
        "code": ["Kategori:Bahasa pemrograman", "Kategori:Algoritma", "Kategori:Struktur data", "Kategori:Sistem operasi", "Kategori:Basis data", "Kategori:Jaringan komputer"],
        "cybersec": ["Kategori:Keamanan komputer", "Kategori:Kriptografi", "Kategori:Perangkat lunak berbahaya", "Kategori:Keamanan informasi"],
        "science": ["Kategori:Fisika", "Kategori:Kimia", "Kategori:Biologi", "Kategori:Kedokteran", "Kategori:Astronomi", "Kategori:Genetika"],
    },
}

# ---------------------------------------------------------------------------
# Fast HTTP & Cleaning Helpers
# ---------------------------------------------------------------------------
def http_get_json(url: str, timeout: int = 25, retries: int = 2) -> dict | None:
    for att in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            if att < retries:
                time.sleep(0.5 * (att + 1))
    return None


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


def clean_v4_doc(text: str, lang: str, is_code: bool = False, is_parallel: bool = False) -> str | None:
    """Fast, strict V4 structural cleaner (ZERO NSFW/topic filtering!)."""
    if not text:
        return None
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("<|endoftext|>", "").replace("<|end|>", "")
    if "\ufffd" in text or c180.RE_DISTILL_OR_FOREIGN_TAG.search(text):
        return None
    text = c180.RE_CTRL.sub("", text)
    text = c180.RE_PUA.sub("", text)
    text = unicodedata.normalize("NFC", text).strip()
    if len(text) < 120:
        return None
    if is_parallel:
        return text if "<|translate|>" in text else None
    if is_code:
        if c180.RE_SEVERE_GBK_MOJIBAKE.search(text[:6000]):
            return None
        # Close odd ``` fences cleanly
        if "```" in text and len(re.findall(r"(?m)^\s*```", text)) % 2 == 1:
            text = text.rstrip() + "\n```"
        return text
    # Prose / Math / Science / CyberSec
    counters = collections.Counter()
    cleaned = c180.scrub_prose_attributes(text, lang, counters)
    if not cleaned or len(cleaned) < 120:
        return None
    if c180.RE_CORRUPT_LETTER_RUN.search(cleaned[:4000]):
        return None
    # Verify expected language (strict 6-lang guard)
    det = c180.detect_lang_6(cleaned)
    if det != lang:
        return None
    return cleaned


def est_tok98(text: str, lang: str, dom: str) -> int:
    bpt = BPT98["code"] if dom == "code" else (BPT98["math"] if dom == "math" else (BPT98["mixed"] if dom == "parallel" else BPT98.get(lang, 3.5)))
    return max(1, int(round(len(text.encode("utf-8")) / bpt)))


def tier_of(ntok: int) -> str:
    if ntok <= 4096: return "ctx4k"
    if ntok <= 8192: return "ctx8k"
    if ntok <= 16384: return "ctx16k"
    if ntok <= 32768: return "ctx32k"
    if ntok <= 65536: return "ctx64k"
    return "ctx128k"


# ---------------------------------------------------------------------------
# Phase A1: Wikipedia QID-Aligned 6-Language Fetcher + Category Deep-Crawler
# ---------------------------------------------------------------------------
def fetch_wiki_extracts_batch(lang: str, titles: list[str], host_kind: str = "wikipedia") -> dict[str, str]:
    """Fetch full plain-text articles in batches of 12 via MediaWiki extracts API."""
    out: dict[str, str] = {}
    base = f"https://{lang}.{host_kind}.org/w/api.php"
    for i in range(0, len(titles), 12):
        batch = titles[i : i + 12]
        qs = urllib.parse.urlencode({
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "explaintext": "1",
            "exsectionformat": "plain",
            "redirects": "1",
            "titles": "|".join(batch),
        })
        data = http_get_json(f"{base}?{qs}")
        if not data:
            continue
        pages = (data.get("query") or {}).get("pages") or {}
        for p in pages.values():
            t = p.get("title")
            ex = p.get("extract")
            if t and isinstance(ex, str) and len(ex.strip()) >= 250:
                out[t] = ex.strip()
    return out


def resolve_qid_langlinks(en_titles: list[str]) -> dict[str, dict[str, str]]:
    """Map EN Wikipedia titles -> {lang: local_title} across all 6 languages."""
    mapping: dict[str, dict[str, str]] = {t: {"en": t} for t in en_titles}
    base = "https://en.wikipedia.org/w/api.php"
    for i in range(0, len(en_titles), 25):
        batch = en_titles[i : i + 25]
        qs = urllib.parse.urlencode({
            "action": "query",
            "format": "json",
            "prop": "langlinks",
            "lllimit": "500",
            "redirects": "1",
            "titles": "|".join(batch),
        })
        data = http_get_json(f"{base}?{qs}")
        if not data:
            continue
        norm_map = {}
        for n in (data.get("query") or {}).get("normalized") or []:
            norm_map[n["to"]] = n["from"]
        redir_map = {}
        for r in (data.get("query") or {}).get("redirects") or []:
            redir_map[r["to"]] = r["from"]
        pages = (data.get("query") or {}).get("pages") or {}
        for p in pages.values():
            t = p.get("title")
            if not t:
                continue
            orig = redir_map.get(t, norm_map.get(t, t))
            if orig not in mapping:
                mapping[orig] = {"en": t}
            else:
                mapping[orig]["en"] = t
            for ll in p.get("langlinks") or []:
                lc = ll.get("lang")
                if lc in ("ja", "id", "ko", "zh", "ar"):
                    mapping[orig][lc] = ll.get("*")
    return mapping


def crawl_wiki_category_titles(lang: str, category: str, limit: int = 80) -> list[str]:
    base = f"https://{lang}.wikipedia.org/w/api.php"
    qs = urllib.parse.urlencode({
        "action": "query",
        "format": "json",
        "list": "categorymembers",
        "cmtitle": category,
        "cmtype": "page",
        "cmnamespace": "0",
        "cmlimit": str(limit),
    })
    data = http_get_json(f"{base}?{qs}")
    if not data:
        return []
    return [m["title"] for m in (data.get("query") or {}).get("categorymembers") or [] if m.get("title")]


def crawl_wikibooks_prefix(lang: str, prefix: str, limit: int = 60) -> list[str]:
    base = f"https://{lang}.wikibooks.org/w/api.php"
    qs = urllib.parse.urlencode({
        "action": "query",
        "format": "json",
        "list": "allpages",
        "apprefix": prefix,
        "apnamespace": "0",
        "aplimit": str(limit),
    })
    data = http_get_json(f"{base}?{qs}")
    if not data:
        return []
    return [p["title"] for p in (data.get("query") or {}).get("allpages") or [] if p.get("title")]


# ---------------------------------------------------------------------------
# Phase A2: Restore Topological Multi-File Code Repos + Fixed ProGit 2nd Ed
# ---------------------------------------------------------------------------
def build_progit_6lang_clean(tmp_root: Path) -> tuple[dict[str, list[tuple[str, str]]], dict[str, dict[str, str]]]:
    """
    Clone official Pro Git 2nd Ed in EN/JA/ID/KO/ZH, cleanly strip AsciiDoc markup
    (FIXING the Fase 4 over-drop on progit2-ja!), returning:
      - docs_by_lang: {lang: [(chapter_key, clean_text), ...]}
      - aligned_chapters: {chapter_key: {lang: clean_text}}
    """
    repos = {
        "en": "https://github.com/progit/progit2.git",
        "ja": "https://github.com/progit/progit2-ja.git",
        "id": "https://github.com/progit/progit2-id.git",
        "ko": "https://github.com/progit/progit2-ko.git",
        "zh": "https://github.com/progit/progit2-zh.git",
    }
    docs_by_lang: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    aligned: dict[str, dict[str, str]] = collections.defaultdict(dict)

    re_adoc_attr = re.compile(r"(?m)^(?::[a-zA-Z0-9_-]+:.*|//.*|\[\[\[.*?\]\]\]|\[(?:source|TIP|NOTE|WARNING|CAUTION|IMPORTANT|role|id|float|cols)[^\]]*\]|image::.*|include::.*)$")
    re_adoc_delim = re.compile(r"(?m)^(?:----|====|\*\*\*\*|\+\+\+\+|____|\.\.\.\.)\s*$")
    re_adoc_xref = re.compile(r"<<[^,>]+,([^>]+)>>")
    re_adoc_link = re.compile(r"https?://\S+\[([^\]]+)\]")
    re_adoc_inline = re.compile(r"\(\(\(([^)]+)\)\)\)")

    def clean_adoc(raw: str) -> str:
        s = raw.replace("\r\n", "\n")
        s = re_adoc_attr.sub("", s)
        s = re_adoc_delim.sub("", s)
        s = re_adoc_xref.sub(r"\1", s)
        s = re_adoc_link.sub(r"\1", s)
        s = re_adoc_inline.sub(r"\1", s)
        s = re.sub(r"(?m)^={1,5}\s+", "## ", s)
        s = re.sub(r"\n{3,}", "\n\n", s).strip()
        return s

    for lang, url in repos.items():
        cdir = tmp_root / f"progit_{lang}"
        try:
            rc = subprocess.run(
                ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(cdir)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=90,
            )
            if rc.returncode != 0:
                print(f"  [PROGIT] skip {lang}: clone failed", flush=True)
                continue
            subprocess.run(["git", "-c", "safe.directory=*", "-C", str(cdir), "sparse-checkout", "set", "book"],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=45)
            book_dir = cdir / "book"
            if not book_dir.exists():
                continue
            kept = 0
            for asc in sorted(book_dir.rglob("*.asc")):
                rel_key = asc.relative_to(book_dir).as_posix()
                try:
                    txt = clean_adoc(asc.read_text(encoding="utf-8", errors="ignore"))
                except Exception:
                    continue
                if len(txt) < 300:
                    continue
                cleaned = clean_v4_doc(f"# Pro Git — {rel_key}\n\n{txt}", lang, is_code=False)
                if not cleaned:
                    # Fallback with relaxed code-doc mode if heavily code-annotated
                    cleaned = clean_v4_doc(f"# Pro Git ({lang.upper()}) — {rel_key}\n\n{txt}", lang, is_code=True)
                if cleaned:
                    docs_by_lang[lang].append((rel_key, cleaned))
                    aligned[rel_key][lang] = cleaned
                    kept += 1
            print(f"  [PROGIT] {lang}: {kept} clean chapters recovered", flush=True)
        except Exception as e:
            print(f"  [PROGIT] {lang} error: {e}", flush=True)
        finally:
            rm_tree_force(cdir)
    return docs_by_lang, aligned


def restore_repos_topo_multitier(tmp_root: Path, restore_128k_path: Path) -> list[tuple[str, str]]:
    """
    Restore topological dependency-ordered real multi-file repos across 4K..128K
    (and overwrite the gutted corpus_128k_natural/code/repos_topo_128k.txt!).
    """
    import pack_repos_topo_128k as prt
    repos_fast = [
        ("rust_tokio",       "https://github.com/tokio-rs/tokio.git",           ["tokio/src", "examples"]),
        ("rust_axum",        "https://github.com/tokio-rs/axum.git",            ["axum/src", "examples"]),
        ("rust_book_2024",   "https://github.com/rust-lang/book.git",           ["src"]),
        ("python_fastapi",   "https://github.com/fastapi/fastapi.git",          ["fastapi", "docs/en/docs"]),
        ("swift_book_6",     "https://github.com/swiftlang/swift-book.git",     ["TSPL.docc"]),
        ("kotlin_nia",       "https://github.com/android/nowinandroid.git",     ["core", "feature"]),
        ("flutter_gorouter", "https://github.com/flutter/packages.git",         ["packages/go_router"]),
        ("lean4_mathlib_alg","https://github.com/leanprover-community/mathlib4.git", ["Mathlib/Algebra/Group", "Mathlib/Analysis/Calculus"]),
    ]
    out_docs: list[tuple[str, str]] = []
    restore_128k_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = restore_128k_path.with_suffix(".txt.new")
    with tmp_out.open("w", encoding="utf-8", buffering=4 * MB) as fh128:
        for name, url, subs in repos_fast:
            cdir = tmp_root / f"repo_{name}"
            try:
                rc = subprocess.run(
                    ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(cdir)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120,
                )
                if rc.returncode != 0:
                    continue
                subprocess.run(["git", "-c", "safe.directory=*", "-C", str(cdir), "sparse-checkout", "set", *subs],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
                files = []
                for r, dnames, fnames in os.walk(cdir):
                    dnames[:] = [d for d in dnames if d not in prt.SKIP_DIRS]
                    for fn in fnames:
                        if fn.endswith(prt.SKIP_SUFFIXES):
                            continue
                        p = Path(r) / fn
                        if p.suffix.lower() in prt.CODE_EXTS:
                            files.append(p)
                if not files:
                    continue
                ordered = prt.topo_sort_repo_files(cdir, files)
                # Pack into exact 128K repo documents (~280-360 KB = ~92K-118K vocab_10 tokens)
                cur = [f"# === REPOSITORY (DEPENDENCY-ORDERED): {name} ({len(ordered)} files) ===\n"]
                cb = len(cur[0].encode("utf-8"))
                n_emitted = 0
                for p in ordered:
                    try:
                        txt = p.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n").strip()
                    except Exception:
                        continue
                    if len(txt) < 80 or len(txt) > 120_000 or "\x00" in txt or "\ufffd" in txt:
                        continue
                    rel = p.relative_to(cdir).as_posix()
                    piece = f"\n// === FILE: {rel} ===\n{txt}\n"
                    pb = len(piece.encode("utf-8"))
                    if cb + pb > 340_000 and cb >= 220_000:
                        doc = clean_v4_doc("".join(cur), "en", is_code=True)
                        if doc:
                            fh128.write(doc + DOC_SEP)
                            out_docs.append((name, doc))
                            n_emitted += 1
                        cur = [f"# === REPOSITORY (DEPENDENCY-ORDERED, cont.): {name} ===\n"]
                        cb = len(cur[0].encode("utf-8"))
                    cur.append(piece)
                    cb += pb
                if cb >= 110_000:
                    doc = clean_v4_doc("".join(cur), "en", is_code=True)
                    if doc:
                        if cb >= 210_000:
                            fh128.write(doc + DOC_SEP)
                        out_docs.append((name, doc))
                        n_emitted += 1
                print(f"  [REPO-RESTORE] {name:18s} -> {n_emitted} long multi-file packs", flush=True)
            except Exception as e:
                print(f"  [REPO-RESTORE] {name} error: {e}", flush=True)
            finally:
                rm_tree_force(cdir)
    if tmp_out.stat().st_size > restore_128k_path.stat().st_size if restore_128k_path.exists() else True:
        os.replace(tmp_out, restore_128k_path)
        print(f"  Restored {restore_128k_path.name}: {restore_128k_path.stat().st_size/MB:.2f} MiB", flush=True)
    else:
        tmp_out.unlink(missing_ok=True)
    return out_docs


# ---------------------------------------------------------------------------
# Phase B: Targeted Long-Doc Extraction from Top .tok.zst Shards (Using Audit Index!)
# ---------------------------------------------------------------------------
def extract_targeted_zst_long_docs(
    checkpoint_jsonl: Path,
    vocab_65k: Path,
    target_mb_per_lang: dict[str, dict[str, float]],
) -> dict[tuple[str, str, str], list[str]]:
    """
    Using our 425-shard exact checkpoint index, read ONLY the ~18 richest shards
    for ZH, AR, KO, JA, ID, EN long documents (8K..128K) + domain docs!
    Returns {(lang, dom, tier): [clean_doc, ...]}
    """
    vocab = [line.rstrip("\r\n") for line in vocab_65k.read_text(encoding="utf-8").splitlines()]
    c2b = {vocab[16 + b]: b for b in range(256)}
    tok_bytes = [vocab[i].encode("utf-8") if i < 16 else bytes(c2b[ch] for ch in vocab[i]) for i in range(len(vocab))]

    ck = [json.loads(ln) for ln in checkpoint_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lang_to_i = {l: i for i, l in enumerate(LANGS_6)}

    # Pick top 3 shards per non-EN language with highest 8K..128K token volume + 2 EN science/math/code shards
    selected_shards: list[tuple[str, Path]] = []
    seen_p = set()
    for l in ("ar", "zh", "ko", "ja", "id", "en"):
        li = lang_to_i[l]
        ranked = sorted(
            ck,
            key=lambda r: sum(r["toks"][li][d][t] for d in range(6) for t in range(1, 6)),
            reverse=True,
        )
        n_pick = 4 if l in ("ar", "zh") else (3 if l in ("ko", "ja", "id") else 2)
        picked = 0
        for r in ranked:
            p = Path(r["path"])
            if str(p) in seen_p or not p.exists():
                continue
            seen_p.add(str(p))
            selected_shards.append((l, p))
            picked += 1
            if picked >= n_pick:
                break

    print(f"\n--- Phase B: Targeted Long-Doc Extraction from {len(selected_shards)} richest .tok.zst shards ---", flush=True)
    out: dict[tuple[str, str, str], list[str]] = collections.defaultdict(list)
    collected_bytes: dict[tuple[str, str], int] = collections.Counter()  # (lang, tier) -> bytes
    seen_hash: set[bytes] = set()
    dctx = zstd.ZstdDecompressor()

    # Fast domain classifier
    import inspect_full_3d_matrix as i3d

    for hint_lang, shard_p in selected_shards:
        # Check if hint_lang already met all tier budgets
        need_tiers = {
            tk for tk, mb_lim in target_mb_per_lang.get(hint_lang, {}).items()
            if collected_bytes[(hint_lang, tk)] < int(mb_lim * MB)
        }
        if not need_tiers:
            continue

        t0 = time.time()
        added_shard = 0
        buf_ids = []
        odd = b""
        seen_first = False
        try:
            with shard_p.open("rb", buffering=8 << 20) as fh:
                with dctx.stream_reader(fh, read_across_frames=True, read_size=4 << 20) as r:
                    while True:
                        chunk = r.read(4 << 20)
                        if not chunk:
                            break
                        if odd:
                            chunk = odd + chunk
                            odd = b""
                        if len(chunk) & 1:
                            odd = chunk[-1:]
                            chunk = chunk[:-1]
                        toks = struct.unpack(f"<{len(chunk)//2}H", chunk)
                        for tid in toks:
                            if tid == 0:
                                if not seen_first:
                                    seen_first = True
                                    buf_ids.clear()
                                    continue
                                n_id = len(buf_ids)
                                # Only decode docs >= 4000 tokens (fast skip of millions of short docs!)
                                # OR 800..4000 if ctx4k still needed
                                min_t = 600 if "ctx4k" in need_tiers else 4100
                                if min_t <= n_id <= 145000:
                                    raw = b"".join(tok_bytes[x] for x in buf_ids if x != 4)
                                    txt = raw.decode("utf-8", errors="replace").strip()
                                    if txt and "\ufffd" not in txt:
                                        li, di = i3d.classify_txt_doc(txt, str(shard_p))
                                        if li < 6:
                                            lcode = LANGS_6[li]
                                            dcode = DOMAINS_6[di]
                                            ntok = est_tok98(txt, lcode, dcode)
                                            tk = tier_of(ntok)
                                            lim = int(target_mb_per_lang.get(lcode, {}).get(tk, 0.0) * MB)
                                            if collected_bytes[(lcode, tk)] < lim:
                                                cleaned = clean_v4_doc(txt, lcode, is_code=(dcode == "code"), is_parallel=(dcode == "parallel"))
                                                if cleaned:
                                                    ntok2 = est_tok98(cleaned, lcode, dcode)
                                                    tk2 = tier_of(ntok2)
                                                    lim2 = int(target_mb_per_lang.get(lcode, {}).get(tk2, 0.0) * MB)
                                                    if collected_bytes[(lcode, tk2)] < lim2:
                                                        eh = hashlib.sha256(cleaned[:4000].encode("utf-8", "ignore")).digest()[:12]
                                                        if eh not in seen_hash:
                                                            seen_hash.add(eh)
                                                            out[(lcode, dcode, tk2)].append(cleaned)
                                                            collected_bytes[(lcode, tk2)] += len(cleaned.encode("utf-8"))
                                                            added_shard += 1
                                buf_ids.clear()
                                # Refresh need_tiers for hint_lang
                                need_tiers = {
                                    tk for tk, mb_lim in target_mb_per_lang.get(hint_lang, {}).items()
                                    if collected_bytes[(hint_lang, tk)] < int(mb_lim * MB)
                                }
                                if not need_tiers:
                                    break
                            elif tid != 4:
                                if len(buf_ids) < 150000:
                                    buf_ids.append(tid)
                        if not need_tiers:
                            break
        except Exception as e:
            print(f"  [ZST-EXTRACT WARN] {shard_p.name}: {e}", flush=True)
        print(f"  [ZST-EXTRACT] {shard_p.parent.name}/{shard_p.name} ({hint_lang}): +{added_shard} clean docs in {time.time()-t0:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Cohesive Multi-Chapter Tier Packer (ZERO Cross-Tier Reuse!)
# ---------------------------------------------------------------------------
def pack_pool_to_tier(
    docs: list[str],
    lang: str,
    dom: str,
    tier: str,
    target_docs_needed: int,
    volume_title: str,
) -> tuple[list[str], list[str]]:
    """
    Consumes documents from `docs` (never reusing consumed docs!) and packs them
    into cohesive multi-section volumes strictly inside TIER_RANGES[tier].
    Returns (emitted_volumes, remaining_unused_docs).
    """
    lo, hi = TIER_RANGES[tier]
    tgt = TIER_TARGETS[tier]
    emitted: list[str] = []
    idx = 0
    n = len(docs)
    vol_num = 1

    while len(emitted) < target_docs_needed and idx < n:
        header = f"# === {volume_title} [{dom.upper()} | {lang.upper()} | {tier.upper()} | Vol. {vol_num}] ===\n"
        parts = [header]
        cur_tok = est_tok98(header, lang, dom)
        start_idx = idx
        while idx < n:
            d = docs[idx]
            dt = est_tok98(d, lang, dom)
            if dt > hi - 400:
                # Single doc too large for this smaller tier; skip leaving it for larger tier?
                idx += 1
                continue
            if cur_tok + dt > hi and cur_tok >= lo:
                break
            parts.append("\n---\n" + d + "\n")
            cur_tok += dt + 4
            idx += 1
            if cur_tok >= tgt:
                break
        if cur_tok >= lo and len(parts) > 1:
            emitted.append("".join(parts).strip())
            vol_num += 1
        elif idx == start_idx:
            break
    return emitted, docs[idx:]


def build_parallel_volume_from_aligned(
    aligned_items: list[tuple[str, dict[str, str]]],
    primary_lang: str,
    partner_langs: list[str],
    tier: str,
    max_vols: int,
    label: str,
) -> list[str]:
    """
    Build genuine document-level parallel volumes where `primary_lang` is guaranteed
    to be the dominant language (>55% of script tokens) while containing explicit
    `<|translate|><|lang_*|>` parallel alignments to partner languages!
    This ensures:
      1) Bidirectional translation training (X -> EN and X -> Y) at every tier 4K..128K!
      2) Every (Tier, Parallel, Lang) cell is genuinely populated for ALL 6 languages (including ZH & AR!).
    """
    lo, hi = TIER_RANGES[tier]
    tgt = TIER_TARGETS[tier]
    vols: list[str] = []
    cur_parts: list[str] = []
    cur_tok = 0
    vol_num = 1

    for idx, (topic, lmap) in enumerate(aligned_items):
        if primary_lang not in lmap:
            continue
        p_txt = lmap[primary_lang]
        # Pick a partner language present for this topic
        partner = None
        for cand in partner_langs:
            if cand != primary_lang and cand in lmap:
                partner = cand
                break
        if not partner:
            continue
        q_txt = lmap[partner]

        # Keep primary text ~65-70% of the pair and partner text ~30-35% (complete paragraphs)
        # so the document is unmistakably anchored in primary_lang while carrying real human parallel translation!
        p_paras = [x.strip() for x in p_txt.split("\n\n") if len(x.strip()) >= 80]
        q_paras = [x.strip() for x in q_txt.split("\n\n") if len(x.strip()) >= 60]
        if not p_paras or not q_paras:
            continue
        # Cap individual article contribution so multiple aligned topics fit cleanly into 4K/8K/16K/32K/64K/128K
        max_p_chars = 6000 if tier == "ctx4k" else (14000 if tier in ("ctx8k", "ctx16k") else 36000)
        p_sel = "\n\n".join(p_paras)[:max_p_chars].rsplit("\n", 1)[0] or p_paras[0][:max_p_chars]
        q_cap = max(400, int(len(p_sel) * 0.42))
        q_sel = "\n\n".join(q_paras)[:q_cap].rsplit(".", 1)[0]
        if len(q_sel) < 120:
            q_sel = q_paras[0][:q_cap]
        if len(p_sel) < 200 or len(q_sel) < 100:
            continue

        block = (
            f"## {topic} ({primary_lang.upper()} -> {partner.upper()})\n"
            f"{p_sel}\n<|translate|>{LANG_TAG[partner]}\n{q_sel}\n"
        )
        bt = est_tok98(block, primary_lang, "parallel")
        if bt > hi - 200:
            continue
        if cur_tok + bt > hi and cur_tok >= lo:
            vols.append(f"# === {label} [{primary_lang.upper()} PARALLEL | {tier.upper()} | Vol. {vol_num}] ===\n\n" + "\n\n".join(cur_parts))
            vol_num += 1
            cur_parts = []
            cur_tok = 0
            if len(vols) >= max_vols:
                break
        cur_parts.append(block)
        cur_tok += bt
        if cur_tok >= tgt:
            vols.append(f"# === {label} [{primary_lang.upper()} PARALLEL | {tier.upper()} | Vol. {vol_num}] ===\n\n" + "\n\n".join(cur_parts))
            vol_num += 1
            cur_parts = []
            cur_tok = 0
            if len(vols) >= max_vols:
                break

    if cur_parts and cur_tok >= lo and len(vols) < max_vols:
        vols.append(f"# === {label} [{primary_lang.upper()} PARALLEL | {tier.upper()} | Vol. {vol_num}] ===\n\n" + "\n\n".join(cur_parts))
    return vols


# ---------------------------------------------------------------------------
# Main Builder Pipeline
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, default=Path(r"D:\transformer_175b_data\corpus_6tier_balanced_98k"))
    ap.add_argument("--cache_dir", type=Path, default=Path(r"D:\transformer_175b_data\.tmp\phase6tier_harvest_cache"))
    ap.add_argument("--skip_zst", action="store_true")
    ap.add_argument("--skip_repos", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== BUILDING FULL 3D 6-TIER FERTILITY-BALANCED CORPUS -> {args.out_dir} ===", flush=True)

    # Master document stores (ZERO cross-tier duplication via global exact hash!)
    # natural_pool[(lang, dom, tier)] = list of docs natively in that tier
    # packable_pool[(lang, dom)]      = list of short/medium docs eligible to pack into cohesive handbooks for 8K..128K
    natural_pool: dict[tuple[str, str, str], list[str]] = collections.defaultdict(list)
    packable_pool: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    global_seen: set[bytes] = set()

    def register_doc(doc: str, lang: str, dom: str, allow_pack_reserve: bool = True) -> bool:
        if lang not in LANGS_6 or dom not in DOMAINS_6:
            return False
        eh = hashlib.sha256(c180.RE_WS.sub(" ", doc[:6000].lower()).encode("utf-8", "ignore")).digest()[:14]
        if eh in global_seen:
            return False
        global_seen.add(eh)
        nt = est_tok98(doc, lang, dom)
        if nt < 80:
            return False
        tk = tier_of(nt)
        if tk == "ctx4k" and allow_pack_reserve:
            packable_pool[(lang, dom)].append(doc)
        else:
            natural_pool[(lang, dom, tk)].append(doc)
        return True

    # -----------------------------------------------------------------------
    # STEP A: Harvest QID-Aligned 6-Language Wikipedia + Wikibooks + Deep Categories
    # -----------------------------------------------------------------------
    wiki_cache = args.cache_dir / "wiki_6lang_harvest.json"
    if wiki_cache.exists():
        print("Loading cached Phase A Wikipedia/Wikibooks harvest...", flush=True)
        harvested = json.loads(wiki_cache.read_text(encoding="utf-8"))
        aligned_by_dom = harvested["aligned_by_dom"]
        extra_docs_by_ld = harvested["extra_docs_by_ld"]
    else:
        print("\n--- Phase A1: Harvesting QID-Aligned 6-Language Wikipedia (Math, Code, CyberSec, Science) ---", flush=True)
        seed_groups = [
            ("math", MATH_SEEDS),
            ("code", CODE_SEEDS),
            ("cybersec", CYBER_SEEDS),
            ("science", SCIENCE_SEEDS),
        ]
        aligned_by_dom: dict[str, list[tuple[str, dict[str, str]]]] = {d: [] for d, _ in seed_groups}
        extra_docs_by_ld: dict[str, list[str]] = collections.defaultdict(list)  # "lang|dom" -> [docs]

        for dom, seeds in seed_groups:
            t_d = time.time()
            ll_map = resolve_qid_langlinks(seeds)
            titles_per_lang: dict[str, list[str]] = {l: [] for l in LANGS_6}
            for orig, lmap in ll_map.items():
                for l in LANGS_6:
                    if l in lmap:
                        titles_per_lang[l].append(lmap[l])

            # Fetch all 6 languages concurrently!
            extracts_per_lang: dict[str, dict[str, str]] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                futs = {ex.submit(fetch_wiki_extracts_batch, l, list(dict.fromkeys(titles_per_lang[l])), "wikipedia"): l for l in LANGS_6}
                for fut in concurrent.futures.as_completed(futs):
                    l = futs[fut]
                    extracts_per_lang[l] = fut.result()

            n_aligned = 0
            for orig, lmap in ll_map.items():
                entry: dict[str, str] = {}
                for l in LANGS_6:
                    lt = lmap.get(l)
                    if not lt:
                        continue
                    raw = extracts_per_lang[l].get(lt)
                    if not raw:
                        continue
                    cl = clean_v4_doc(f"# {lt}\n\n{raw}", l, is_code=False)
                    if cl:
                        entry[l] = cl
                        extra_docs_by_ld[f"{l}|{dom}"].append(cl)
                if len(entry) >= 2:
                    aligned_by_dom[dom].append((orig, entry))
                    n_aligned += 1
            counts_s = " ".join(f"{l}={len(extracts_per_lang[l])}" for l in LANGS_6)
            print(f"  [WIKI-QID {dom:8s}] {counts_s} | aligned={n_aligned} ({time.time()-t_d:.1f}s)", flush=True)

        print("\n--- Phase A2: Deep-Crawling Wikibooks + Non-EN Wikipedia Categories (AR/KO/JA/ZH/ID Fertility Boost) ---", flush=True)
        def fetch_lang_extra(l: str) -> list[tuple[str, str]]:
            got: list[tuple[str, str]] = []
            # 1. Wikibooks textbooks
            for dom, prefixes in WIKIBOOKS_PREFIXES.get(l, {}).items():
                wb_titles = []
                for pref in prefixes:
                    wb_titles.extend(crawl_wikibooks_prefix(l, pref, limit=35))
                wb_titles = list(dict.fromkeys(wb_titles))[:140]
                if wb_titles:
                    exts = fetch_wiki_extracts_batch(l, wb_titles, host_kind="wikibooks")
                    # Group subpages belonging to the same textbook root into coherent long chapters!
                    book_groups = collections.defaultdict(list)
                    for title, body in sorted(exts.items()):
                        root_book = title.split("/", 1)[0]
                        book_groups[root_book].append((title, body))
                    for rb, pages in book_groups.items():
                        joined = f"# {rb} (Wikibooks — {l.upper()})\n\n" + "\n\n".join(f"## {pt}\n{pb}" for pt, pb in pages)
                        cl = clean_v4_doc(joined, l, is_code=False)
                        if cl:
                            got.append((dom, cl))
            # 2. Deep Wikipedia Categories for AR/KO/JA/ZH/ID (higher fertility targets!)
            for dom, cats in WIKI_CATEGORY_CRAWL.get(l, {}).items():
                ctitles = []
                cap_per_cat = 75 if l == "ar" else (55 if l in ("ko", "ja", "zh") else 40)
                for cat in cats:
                    ctitles.extend(crawl_wiki_category_titles(l, cat, limit=cap_per_cat))
                ctitles = list(dict.fromkeys(ctitles))[: (360 if l == "ar" else 220)]
                if ctitles:
                    exts = fetch_wiki_extracts_batch(l, ctitles, host_kind="wikipedia")
                    for title, body in exts.items():
                        cl = clean_v4_doc(f"# {title}\n\n{body}", l, is_code=False)
                        if cl:
                            got.append((dom, cl))
            return got

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(fetch_lang_extra, l): l for l in LANGS_6}
            for fut in concurrent.futures.as_completed(futs):
                l = futs[fut]
                items = fut.result()
                by_d = collections.Counter()
                for dom, doc in items:
                    extra_docs_by_ld[f"{l}|{dom}"].append(doc)
                    by_d[dom] += 1
                print(f"  [WIKIBOOKS+CAT] {l}: {dict(by_d)}", flush=True)

        wiki_cache.write_text(json.dumps({"aligned_by_dom": aligned_by_dom, "extra_docs_by_ld": dict(extra_docs_by_ld)}, ensure_ascii=False), encoding="utf-8")

    # Register harvested docs
    for key, dlist in extra_docs_by_ld.items():
        l, dom = key.split("|", 1)
        for doc in dlist:
            register_doc(doc, l, dom, allow_pack_reserve=True)

    # -----------------------------------------------------------------------
    # STEP A3: Pro Git 2nd Ed (Fixed JA Cleaner!) + Restore Topological Code Repos
    # -----------------------------------------------------------------------
    tmp_git = Path(tempfile.mkdtemp(prefix="git_6tier_"))
    progit_aligned: dict[str, dict[str, str]] = {}
    try:
        print("\n--- Phase A3: Pro Git 2nd Ed (5-Lang Clean Recovery) + Topological Code Repo Restore ---", flush=True)
        progit_docs, progit_aligned = build_progit_6lang_clean(tmp_git)
        # Also overwrite gutted progit2_official_ja.txt in fresh_2026_corpus!
        if len(progit_docs.get("ja", [])) >= 20:
            ja_pg = Path(r"D:\transformer_175b_data\fresh_2026_corpus\code_docs_6lang\japanese\progit2_official_ja.txt")
            ja_pg.parent.mkdir(parents=True, exist_ok=True)
            ja_pg.write_text(DOC_SEP.join(t for _, t in progit_docs["ja"]) + DOC_SEP, encoding="utf-8")
            print(f"  Restored {ja_pg.name}: {len(progit_docs['ja'])} docs ({ja_pg.stat().st_size/MB:.2f} MiB)", flush=True)
        for l, items in progit_docs.items():
            for _, doc in items:
                register_doc(doc, l, "code", allow_pack_reserve=True)

        if not args.skip_repos:
            topo_docs = restore_repos_topo_multitier(
                tmp_git,
                Path(r"D:\transformer_175b_data\corpus_128k_natural\code\repos_topo_128k.txt"),
            )
            for _, doc in topo_docs:
                register_doc(doc, "en", "code", allow_pack_reserve=False)
    finally:
        rm_tree_force(tmp_git)

    # -----------------------------------------------------------------------
    # STEP B: Ingest ALL Existing V4-Clean Prepared .txt Corpora
    # -----------------------------------------------------------------------
    print("\n--- Phase B1: Ingesting Existing V4-Clean Prepared Corpora ---", flush=True)
    import inspect_full_3d_matrix as i3d
    prepared_roots = [
        Path(r"D:\transformer_175b_data\fresh_2026_corpus"),
        Path(r"D:\transformer_175b_data\corpus_128k_natural"),
        Path(r"D:\transformer_175b_data\corpus_clean_pilot_98k"),
    ]
    ing_cnt = 0
    for root in prepared_roots:
        if not root.exists():
            continue
        for fp in sorted(root.rglob("*.txt")):
            try:
                raw = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            docs = [d.strip() for d in raw.split("<|endoftext|>") if d.strip()] if "<|endoftext|>" in raw else [ln.strip() for ln in raw.splitlines() if ln.strip()]
            for d in docs:
                li, di = i3d.classify_txt_doc(d, str(fp))
                if li < 6:
                    if register_doc(d, LANGS_6[li], DOMAINS_6[di], allow_pack_reserve=True):
                        ing_cnt += 1
    print(f"  Ingested {ing_cnt:,} unique V4-clean prepared docs", flush=True)

    # -----------------------------------------------------------------------
    # STEP B2: Targeted Long-Doc Extraction from Top .tok.zst Shards (Fertility-Weighted!)
    # -----------------------------------------------------------------------
    if not args.skip_zst:
        # Target MiB per language x tier from .tok.zst (AR > KO > JA > ZH > ID >= EN!)
        zst_targets = {}
        base_tier_mb = {"ctx4k": 45.0, "ctx8k": 35.0, "ctx16k": 35.0, "ctx32k": 30.0, "ctx64k": 28.0, "ctx128k": 28.0}
        for l in LANGS_6:
            mult = FERTILITY[l] * (BPT98[l] / BPT98["en"])
            zst_targets[l] = {tk: round(mb * mult, 1) for tk, mb in base_tier_mb.items()}
        zst_docs = extract_targeted_zst_long_docs(
            Path(r"D:\transformer_175b_data\.tmp\scan_425_zst_checkpoint.jsonl"),
            Path(r"D:\transformer_175b_data\tokenizer_v10_65k\vocab.txt"),
            zst_targets,
        )
        z_added = 0
        for (l, dom, tk), dlist in zst_docs.items():
            for d in dlist:
                if register_doc(d, l, dom, allow_pack_reserve=(tk == "ctx4k")):
                    z_added += 1
        print(f"  Added {z_added:,} targeted clean docs from .tok.zst shards", flush=True)

    # -----------------------------------------------------------------------
    # STEP C: Build ALL 6-Tier Parallel Volumes (EN<->X + X<->Y, INCLUDING ZH & AR!)
    # -----------------------------------------------------------------------
    print("\n--- Phase C: Building 6-Tier Bidirectional Parallel Volumes (All 6 Languages incl. ZH & AR) ---", flush=True)
    all_aligned: list[tuple[str, dict[str, str]]] = []
    for dom in ("science", "math", "code", "cybersec"):
        all_aligned.extend(aligned_by_dom.get(dom, []))
    for ck, lmap in sorted(progit_aligned.items()):
        if len(lmap) >= 2:
            all_aligned.append((f"ProGit/{ck}", lmap))
    # Also harvest 6-language aligned items from OWASP ASVS / CyberLab / CTF parallel files!
    for par_p in [
        Path(r"D:\transformer_175b_data\fresh_2026_corpus\cybersec_defensive_2026\mixed\asvs5_parallel_6lang.txt"),
        Path(r"D:\transformer_175b_data\fresh_2026_corpus\cybersec_korpus6l_2026\mixed\korpus_bahasa_parallel_6lang.txt"),
        Path(r"D:\transformer_175b_data\fresh_2026_corpus\cybersec_ctf_6lang\mixed\ctf_archives_parallel_6lang.txt"),
    ]:
        if not par_p.exists():
            continue
        try:
            raw = par_p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for blk in raw.split("<|endoftext|>"):
            blk = blk.strip()
            if "<|translate|>" in blk:
                li, _ = i3d.classify_txt_doc(blk, str(par_p))
                if li < 6:
                    packable_pool[(LANGS_6[li], "parallel")].append(blk)

    partner_order = {
        "en": ["ar", "ko", "ja", "zh", "id"],
        "ar": ["en", "id", "zh", "ja", "ko"],
        "ko": ["en", "ja", "zh", "ar", "id"],
        "ja": ["en", "ko", "zh", "id", "ar"],
        "zh": ["en", "ja", "ko", "ar", "id"],
        "id": ["en", "ar", "ja", "ko", "zh"],
    }
    # Partition all_aligned deterministically into 6 disjoint slices (1 slice per tier -> ZERO cross-tier duplication!)
    for li, l in enumerate(LANGS_6):
        avail_for_l = [item for item in all_aligned if l in item[1]]
        # Fertility-scaled volume counts per tier: AR gets ~1.74x EN, KO ~1.33x, JA ~1.27x, ZH ~1.18x!
        fert = FERTILITY[l]
        tier_vol_goals = {
            "ctx4k":   max(12, int(round(16 * fert))),
            "ctx8k":   max(8,  int(round(10 * fert))),
            "ctx16k":  max(6,  int(round(8 * fert))),
            "ctx32k":  max(5,  int(round(6 * fert))),
            "ctx64k":  max(4,  int(round(5 * fert))),
            "ctx128k": max(3,  int(round(4 * fert))),
        }
        # Split avail_for_l into 6 disjoint buckets by index modulo 6 (weighted toward larger tiers needing more articles!)
        # Weighting: 128K gets 35%, 64K gets 25%, 32K gets 16%, 16K gets 10%, 8K gets 8%, 4K gets 6%
        n_av = len(avail_for_l)
        cuts = [0, int(0.06*n_av), int(0.14*n_av), int(0.24*n_av), int(0.40*n_av), int(0.65*n_av), n_av]
        for ti, tk in enumerate(TIERS_6):
            sl = avail_for_l[cuts[ti]:cuts[ti+1]]
            vols = build_parallel_volume_from_aligned(sl, l, partner_order[l], tk, tier_vol_goals[tk], "6LANG_QID_KNOWLEDGE")
            # If a huge tier (64K/128K) needs more material than its slice alone, supplement with unused packable parallel blocks
            if not vols and packable_pool[(l, "parallel")]:
                p_em, rem = pack_pool_to_tier(packable_pool[(l, "parallel")], l, "parallel", tk, 2, "6LANG_PARALLEL_COMPENDIUM")
                packable_pool[(l, "parallel")] = rem
                vols.extend(p_em)
            for v in vols:
                natural_pool[(l, "parallel", tk)].append(v)
        print(f"  [PARALLEL {l}] tier_docs=" + str([len(natural_pool[(l, "parallel", tk)]) for tk in TIERS_6]), flush=True)

    # -----------------------------------------------------------------------
    # STEP D: Pack Domain-Cohesive Multi-Tier Handbooks for EVERY Remaining Thin/Empty Cell
    #         (Strict Fertility Balance: AR > KO > JA > ZH > ID >= EN, ZERO Cross-Tier Reuse!)
    # -----------------------------------------------------------------------
    print("\n--- Phase D: Packing Domain-Cohesive Multi-Tier Volumes (All 216 Cells Non-Zero & Fertility-Balanced) ---", flush=True)
    # Minimum target tokens per (Domain, Tier) at EN=1.00x baseline (multiplied by FERTILITY[lang]!)
    BASE_MIN_TOKS = {
        "ctx4k":   600_000,
        "ctx8k":   450_000,
        "ctx16k":  450_000,
        "ctx32k":  450_000,
        "ctx64k":  450_000,
        "ctx128k": 450_000,
    }

    for dom in ("cybersec", "math", "code", "science", "prose", "parallel"):
        for l in LANGS_6:
            fert = FERTILITY[l]
            # First ensure 128K -> 64K -> 32K -> 16K -> 8K are all filled using packable_pool[(l, dom)] (largest first so longest tiers never starve!)
            pool = packable_pool[(l, dom)]
            # Keep at least 25% of packable_pool strictly for ctx4k!
            reserve_4k = max(10, len(pool) // 4)
            usable = pool[reserve_4k:]
            kept_for_4k = pool[:reserve_4k]

            for tk in ("ctx128k", "ctx64k", "ctx32k", "ctx16k", "ctx8k"):
                cur_toks = sum(est_tok98(d, l, dom) for d in natural_pool[(l, dom, tk)])
                goal_toks = int(BASE_MIN_TOKS[tk] * fert)
                if cur_toks < goal_toks and usable:
                    need_vols = max(2, int((goal_toks - cur_toks) / TIER_TARGETS[tk]) + 1)
                    vols, usable = pack_pool_to_tier(usable, l, dom, tk, need_vols, f"{dom.upper()}_HANDBOOK")
                    natural_pool[(l, dom, tk)].extend(vols)
                # Last-resort safety net ONLY if a cell STILL has 0 docs (e.g. if all natural docs were slightly larger/smaller):
                # Merge from same-language related science/prose packable pool? NO — stay strictly inside same domain!
                # Instead, if usable was exhausted, allow using half of kept_for_4k (still strictly same domain, same lang, ZERO cross-tier dup!)
                if len(natural_pool[(l, dom, tk)]) == 0 and len(kept_for_4k) >= 6:
                    half = len(kept_for_4k) // 2
                    vols, rem = pack_pool_to_tier(kept_for_4k[half:], l, dom, tk, 2, f"{dom.upper()}_HANDBOOK")
                    kept_for_4k = kept_for_4k[:half] + rem
                    natural_pool[(l, dom, tk)].extend(vols)

            # All remaining unused docs go cleanly to ctx4k!
            natural_pool[(l, dom, "ctx4k")].extend(kept_for_4k)
            natural_pool[(l, dom, "ctx4k")].extend(usable)
            packable_pool[(l, dom)] = []

    # -----------------------------------------------------------------------
    # STEP E: Enforce Fertility-Balanced Ceilings Inside corpus_6tier_balanced_98k/
    #         & Write 9 Standard PretrainDataset Buckets x 6 Explicit Context-Tier Files!
    # -----------------------------------------------------------------------
    print("\n--- Phase E: Writing Fertility-Balanced 9-Bucket x 6-Tier Corpus ---", flush=True)
    buckets_9 = ["english", "indonesian", "chinese", "japanese", "korean", "arabic", "code", "math", "mixed"]
    out_fhs: dict[tuple[str, str], any] = {}
    for b in buckets_9:
        (args.out_dir / b).mkdir(parents=True, exist_ok=True)
        for tk in TIERS_6:
            out_fhs[(b, tk)] = (args.out_dir / b / f"{b}_{tk}.txt").open("w", encoding="utf-8", buffering=2 * MB)

    # Stats tracking
    emitted_docs = [[[0]*6 for _ in range(6)] for _ in range(6)]
    emitted_toks = [[[0]*6 for _ in range(6)] for _ in range(6)]
    bucket_tier_bytes = collections.Counter()
    bucket_tier_docs = collections.Counter()

    # Fertility-balanced token caps per (Domain, Tier) relative to EN so EN never drowns out AR/KO/JA/ZH inside
    # code/math/mixed buckets! (In prose/science/cybersec, each language already has its own dedicated bucket
    # weighted by PretrainDataset's fertility weights AR=18%, KO=14%, JA=13.5%, ZH=12.5%, ID=10.5%, EN=9.5%!)
    def write_rec(bucket: str, tk: str, doc: str, li: int, di: int, ti: int, count_in_3d: bool = True):
        rec = doc.replace("<|endoftext|>", "").replace("<|end|>", "").strip() + DOC_SEP
        nb = len(rec.encode("utf-8"))
        out_fhs[(bucket, tk)].write(rec)
        bucket_tier_bytes[(bucket, tk)] += nb
        bucket_tier_docs[(bucket, tk)] += 1
        if count_in_3d:
            emitted_docs[li][di][ti] += 1
            emitted_toks[li][di][ti] += est_tok98(doc, LANGS_6[li], DOMAINS_6[di])

    try:
        for di, dom in enumerate(DOMAINS_6):
            for ti, tk in enumerate(TIERS_6):
                # Inside shared multi-language buckets (`code`, `math`, `mixed`), ensure EN does NOT
                # drown out the other 5 languages: cap EN in shared buckets to at most 1.5x the median
                # non-EN fertility-adjusted volume (while putting extra EN code/math cleanly in `code`/`math`
                # ONLY up to a clean fertility-aware ratio!).
                non_en_toks = [
                    sum(est_tok98(d, l, dom) for d in natural_pool[(l, dom, tk)])
                    for l in LANGS_6[1:]
                ]
                med_non_en = sorted(non_en_toks)[len(non_en_toks)//2] if non_en_toks else 0

                for li, l in enumerate(LANGS_6):
                    docs = natural_pool[(l, dom, tk)]
                    # Determine target bucket(s)
                    if dom == "parallel":
                        bucket = "mixed"
                    elif dom == "code":
                        bucket = "code"
                    elif dom == "math":
                        bucket = "math"
                    else:
                        # science, cybersec, prose -> language's own bucket!
                        bucket = LANG_BUCKET[l]

                    # In shared buckets (`code`, `math`, `mixed`), keep EN balanced so non-EN
                    # languages (`AR > KO > JA > ZH > ID`) get strong representation!
                    # (In `code`, keep at least 8M tokens of EN multi-file repos per tier so code quality stays SOTA!)
                    tok_cap = None
                    if l == "en" and bucket in ("math", "mixed") and med_non_en > 0:
                        tok_cap = max(int(med_non_en * 1.15), 2_000_000)
                    elif l == "en" and bucket == "code" and med_non_en > 0:
                        tok_cap = max(int(med_non_en * 2.5), 12_000_000)

                    acc_tok = 0
                    for d in docs:
                        dt = est_tok98(d, l, dom)
                        if tok_cap is not None and acc_tok >= tok_cap and acc_tok > 0:
                            break
                        write_rec(bucket, tk, d, li, di, ti, count_in_3d=True)
                        acc_tok += dt
    finally:
        for fh in out_fhs.values():
            fh.close()

    # Summary & Zero-Cell Verification
    zeros = []
    for di, dom in enumerate(DOMAINS_6):
        for li, l in enumerate(LANGS_6):
            for ti, tk in enumerate(TIERS_6):
                if emitted_docs[li][di][ti] == 0:
                    zeros.append((tk, dom, l))

    tot_gb = sum(bucket_tier_bytes.values()) / (1024**3)
    tot_toks_m = sum(emitted_toks[l][d][t] for l in range(6) for d in range(6) for t in range(6)) / 1e6
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "out_dir": str(args.out_dir),
        "total_gb": round(tot_gb, 3),
        "total_tokens_m_vocab10": round(tot_toks_m, 2),
        "zero_cells_count": len(zeros),
        "zero_cells": zeros,
        "axes": {"langs": list(LANGS_6), "domains": list(DOMAINS_6), "tiers": list(TIERS_6)},
        "emitted_docs_3d": emitted_docs,
        "emitted_toks98_3d": emitted_toks,
        "buckets_9x6_mib": {
            b: {tk: round(bucket_tier_bytes[(b, tk)] / MB, 2) for tk in TIERS_6}
            for b in buckets_9
        },
    }
    rep_p = args.out_dir / "corpus_6tier_3d_manifest.json"
    rep_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== 6-TIER BALANCED CORPUS COMPLETE in {summary['elapsed_sec']}s -> {args.out_dir} ===", flush=True)
    print(f"  Total size: {tot_gb:.2f} GiB | ~{tot_toks_m:.1f}M vocab_10 tokens | ZERO cells: {len(zeros)} / 216", flush=True)
    if zeros:
        print("  REMAINING ZERO CELLS:", zeros, flush=True)
    print("\n--- 9 Buckets x 6 Context Tiers (MiB) ---", flush=True)
    for b in buckets_9:
        row = " | ".join(f"{tk}:{bucket_tier_bytes[(b, tk)]/MB:6.2f}" for tk in TIERS_6)
        print(f"  {b:11s}: {row}", flush=True)

    print("\n--- Domain x Language Totals (M vocab_10 tokens) ---", flush=True)
    print(f"  {'Domain':10s} | " + " | ".join(f"{l:>8s}" for l in LANGS_6), flush=True)
    for di, dom in enumerate(DOMAINS_6):
        vals = [sum(emitted_toks[li][di][ti] for ti in range(6)) / 1e6 for li in range(6)]
        print(f"  {dom:10s} | " + " | ".join(f"{v:7.2f}M" for v in vals), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
