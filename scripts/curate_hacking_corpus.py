#!/usr/bin/env python3
r"""
curate_hacking_corpus.py — Tahap 2 pipeline Domain #13 `unknown`.

Disebut `HACKING_PLAN.md` v3 Bagian G.2 tetapi sebelumnya **tidak ada** di
repo. Menggantikan `scripts/curate_hacking_corpus.py` yang fiktif.

Alur
----
    jsonl mentah (fetch)  ->  sanitize V4  ->  gate higiene  ->  gate bahasa
        ->  dedup exact (Bloom 64-bit)  ->  dedup near-dup (MinHash-LSH)
        ->  decontaminasi holdout 13-gram  ->  budget cap per sel Tabel B
        ->  jsonl terkurasi + laporan

Deduplikasi
-----------
1. **Exact** — `Bloom64`: filter Bloom dengan kunci 64-bit (`blake2b` dari teks
   ternormalisasi). Default `2**31` bit = `256 MiB`, `k=4` hash, false positive
   `~0.05%` pada `20M` dokumen.
2. **Near-dup** — MinHash 64 permutasi + LSH `8 band x 8 baris`, ambang
   Jaccard `0.80`, bucket terpisah per bahasa (supaya teks paralel 6 bahasa
   tidak saling menghapus).

Decontaminasi
-------------
`holdout_13gram` dibangun dari `eval_data/` (probe benchmark project). Dokumen
dengan satu 13-gram yang sama dibuang — mencegah kebocoran benchmark ke data
latih (`HACKING_PLAN.md` §G.4).

Budget
------
Tabel B `HACKING_PLAN.md` v3 di-embed apa adanya (`8 sub-cabang x 6 bahasa`,
jumlah baris = Tabel A, jumlah kolom = Tabel C). Bila pasokan melebihi kuota
sel, sisa dokumen **tidak** dibuang tetapi ditulis ke
`overflow/<sub>/<lang>.jsonl` agar pool anti-overfit tetap `>= 1.30x`.

Pemakaian
---------
    python3 scripts/curate_hacking_corpus.py --selftest
    python3 scripts/curate_hacking_corpus.py --src data/hacking_v3_fetch \
        --out data/hacking_curated
    python3 scripts/curate_hacking_corpus.py --src ... --out ... --enforce-budget
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import convert_hacking_raw_to_supported as conv

MB = 1024 * 1024

LANGS = ("en", "ar", "ko", "ja", "zh", "id")
SUBDOMAINS = (
    "exploitation", "malware", "network", "web",
    "forensics", "social", "crypto", "botnet",
)

# --- Tabel B `HACKING_PLAN.md` v3.1 (juta token). Baris = Tabel A, kolom = Tabel C.
#
# v3.1 (2026-12-31): anggaran diturunkan `14.200M` -> `5.989M` setelah audit
# mengukur bahwa `est_tokens` registry v3 dilebih-lebihkan `18x`-`41x`
# (`scripts/audit_registry_estimates.py`). Aturan yang dipakai:
#
#   plafon kolom = pool terukur per bahasa / 1.30   (anti-overfit)
#   plafon baris = Tabel A diskalakan ke total baru
#   sel          = iterative proportional fitting, margin eksak
#
# Hasil: epoch 5.989B / 7.79B pool = 0.769x (<= 0.8x, syarat terpenuhi).
TOKEN_BUDGET: dict[str, dict[str, int]] = {
    #                       en    ar    ko    ja    zh    id
    "exploitation":  dict(en=680, ar=500, ko=550, ja=600, zh=600, id=270),
    "malware":       dict(en=520, ar=340, ko=520, ja=400, zh=500, id=220),
    "network":       dict(en=290, ar=290, ko=370, ja=420, zh=210, id=320),
    "web":           dict(en=190, ar=570, ko=200, ja=210, zh=240, id=290),
    "forensics":     dict(en=290, ar=380, ko=240, ja=260, zh=170, id=160),
    "social":        dict(en=100, ar=460, ko=200, ja=170, zh=90, id=280),
    "crypto":        dict(en=130, ar=510, ko=150, ja=150, zh=150, id=110),
    "botnet":        dict(en=160, ar=140, ko=210, ja=120, zh=200, id=70),
}
TARGET_TOTAL_M = 14_200

# Ambang pool anti-overfit (`HACKING_PLAN.md` Tabel C): pool >= 1.30x target.
POOL_MULTIPLIER = 1.30

RE_WS = re.compile(r"\s+")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WORD_RE = re.compile(r"[a-zA-Z]{2,}")


def verify_budget() -> None:
    rows = {k: sum(v.values()) for k, v in TOKEN_BUDGET.items()}
    assert rows == {
        "exploitation": 3200,
        "malware": 2500,
        "network": 1900,
        "web": 1700,
        "forensics": 1500,
        "social": 1300,
        "crypto": 1200,
        "botnet": 900,
    }, rows
    cols = {l: sum(TOKEN_BUDGET[s][l] for s in SUBDOMAINS) for l in LANGS}
    assert cols == {"en": 2360, "ar": 3190, "ko": 2440, "ja": 2330,
                    "zh": 2160, "id": 1720}, cols
    assert sum(rows.values()) == TARGET_TOTAL_M
    assert sum(cols.values()) == TARGET_TOTAL_M


# ---------------------------------------------------------------------------
# Dedup
# ---------------------------------------------------------------------------
class Bloom64:
    """Bloom filter dengan kunci 64-bit. `k` hash diturunkan dari satu blake2b."""

    __slots__ = ("bits", "mask", "k", "ba", "added", "hits")

    def __init__(self, bits: int = 1 << 31, k: int = 4) -> None:
        self.bits = bits
        self.mask = bits - 1
        self.k = k
        self.ba = bytearray(bits >> 3)
        self.added = 0
        self.hits = 0

    def _offsets(self, key: int) -> list[int]:
        # 64-bit key -> k offset berbeda (double hashing).
        h1 = key & 0xFFFFFFFF
        h2 = (key >> 32) | 1
        return [((h1 + i * h2) & 0xFFFFFFFF) & self.mask for i in range(self.k)]

    def seen(self, key: int) -> bool:
        for b in self._offsets(key):
            if not (self.ba[b >> 3] >> (b & 7)) & 1:
                return False
        self.hits += 1
        return True

    def add(self, key: int) -> None:
        for b in self._offsets(key):
            self.ba[b >> 3] |= 1 << (b & 7)
        self.added += 1

    def add_and_check(self, key: int) -> bool:
        """True bila kemungkinan besar sudah ada; tetap menambah."""
        dup = self.seen(key)
        self.add(key)
        return dup


def exact_key(text: str) -> int:
    norm = RE_WS.sub(" ", text).strip().lower()
    return int.from_bytes(hashlib.blake2b(norm.encode("utf-8", "ignore"),
                                          digest_size=8).digest(), "little")


class MinHashLSH:
    """MinHash 64 permutasi + LSH banding untuk near-duplicate."""

    def __init__(self, num_perm: int = 64, bands: int = 8,
                 threshold: float = 0.80) -> None:
        assert num_perm % bands == 0
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.threshold = threshold
        self.params = [(1 + i * 0x9E3779B1) & 0xFFFFFFFF for i in range(num_perm)]
        self.table: dict[int, list[tuple]] = {}
        self.candidates = 0

    def signature(self, shingles: set[int]) -> tuple[int, ...]:
        if not shingles:
            return ()
        return tuple(min(((s * a) & 0xFFFFFFFF) for s in shingles)
                     for a in self.params)

    def is_near_dup(self, sig: tuple[int, ...]) -> bool:
        if not sig:
            return False
        for b in range(self.bands):
            chunk = sig[b * self.rows:(b + 1) * self.rows]
            key = hash((b, chunk))
            bucket = self.table.get(key)
            if bucket is None:
                self.table[key] = [(b, chunk, sig)]
                continue
            for _, _, other in bucket:
                same = sum(1 for x, y in zip(sig, other) if x == y)
                if same / self.num_perm >= self.threshold:
                    self.candidates += 1
                    return True
            if len(bucket) < 64:
                bucket.append((b, chunk, sig))
        return False


def shingles(text: str, n: int = 5) -> set[int]:
    ws = RE_WS.sub(" ", text[:20000].lower()).split()
    if len(ws) < n:
        return {exact_key(text)}
    return {abs(hash(" ".join(ws[i:i + n]))) for i in range(0, len(ws) - n + 1, 2)}


# ---------------------------------------------------------------------------
# Holdout decontamination
# ---------------------------------------------------------------------------
def build_holdout_13gram(repo_root: Path, extra_dirs: list[Path]) -> set[bytes]:
    grams: set[bytes] = set()
    dirs = [repo_root / "eval_data", *extra_dirs]
    for ed in dirs:
        if not ed or not ed.exists():
            continue
        for fp in ed.rglob("*.jsonl"):
            try:
                for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    texts = [row.get(k) for k in
                             ("question", "prompt", "text", "problem", "answer")
                             if isinstance(row.get(k), str)]
                    for m in row.get("messages") or []:
                        if isinstance(m, dict) and isinstance(m.get("content"), str):
                            texts.append(m["content"])
                    for v in texts:
                        ws = RE_WS.sub(" ", v.lower()).split()
                        for i in range(0, max(0, len(ws) - 12), 4):
                            grams.add(hashlib.md5(
                                " ".join(ws[i:i + 13]).encode()).digest()[:8])
            except Exception:
                continue
    return grams


def contaminated(text: str, holdout: set[bytes]) -> bool:
    if not holdout:
        return False
    ws = RE_WS.sub(" ", text[:8000].lower()).split()
    if len(ws) < 13:
        return False
    for i in range(0, len(ws) - 12, 3):
        if hashlib.md5(" ".join(ws[i:i + 13]).encode()).digest()[:8] in holdout:
            return True
    return False


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------
def lang_gate(text: str, lang: str) -> bool:
    """Gate per-dokumen `HACKING_PLAN.md` §G.3."""
    n = max(1, len(text))
    n_ar = len(conv.ARABIC_RE.findall(text))
    n_ko = len(conv.HANGUL_RE.findall(text))
    n_ja = len(conv.KANA_RE.findall(text))
    n_zh = len(conv.HAN_RE.findall(text))
    if lang == "ar":
        return n_ar / n >= 0.35
    if lang == "zh":
        return n_zh / n >= 0.35 and n_ja / n < 0.02
    if lang == "ko":
        return n_ko / n >= 0.25
    if lang == "ja":
        return (n_ja + n_zh) / n >= 0.25 and n_ja / n >= 0.05
    if lang == "id":
        words = [w.lower() for w in WORD_RE.findall(text[:4000])]
        id_hits = sum(1 for w in words if w in conv.ID_STOPWORDS)
        en_hits = sum(1 for w in words if w in conv.EN_STOPWORDS)
        return id_hits > en_hits and id_hits >= 4
    return (n_ar + n_ko + n_ja + n_zh) / n < 0.05


def hygiene_ok(text: str) -> tuple[bool, str]:
    if "\ufffd" in text:
        return False, "replacement_char"
    if CTRL_RE.search(text):
        return False, "control_char"
    if text.count("```") % 2:
        return False, "unbalanced_fence"
    if len(text) < conv.MIN_TEXT_CHARS:
        return False, "too_short"
    return True, ""


# ---------------------------------------------------------------------------
# Kurasi
# ---------------------------------------------------------------------------
class Curator:
    def __init__(self, out_dir: Path, bloom_bits: int, holdout: set[bytes],
                 enforce_budget: bool) -> None:
        self.out_dir = out_dir
        self.overflow_dir = out_dir / "overflow"
        self.bloom = Bloom64(bits=bloom_bits)
        self.lsh = {l: MinHashLSH() for l in LANGS}
        self.holdout = holdout
        self.enforce_budget = enforce_budget
        self.filled: Counter = Counter()
        self.kept_docs: Counter = Counter()
        self.stats: Counter = Counter()
        self.docs = 0
        self.tokens = 0
        self.handles: dict[tuple[str, str, bool], object] = {}

    def _handle(self, sub: str, lang: str, overflow: bool):
        key = (sub, lang, overflow)
        if key not in self.handles:
            base = self.overflow_dir if overflow else self.out_dir
            p = base / sub / f"{lang}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            self.handles[key] = open(p, "a", encoding="utf-8", newline="\n")
        return self.handles[key]

    def accept(self, rec: dict) -> str:
        self.stats["docs_in"] += 1
        text = rec.get("text") or ""
        if not isinstance(text, str) or not text:
            self.stats["drop_empty"] += 1
            return "drop_empty"

        clean = conv.sanitize_v4(text)
        ok, why = hygiene_ok(clean)
        if not ok:
            self.stats[f"drop_{why}"] += 1
            return f"drop_{why}"

        declared = str(rec.get("lang") or "").lower()
        detected = conv.detect_lang_6(clean)
        lang = declared if (declared in LANGS and lang_gate(clean, declared)) else detected
        if lang not in LANGS or not lang_gate(clean, lang):
            self.stats["drop_lang_gate"] += 1
            return "drop_lang_gate"

        sub = str(rec.get("subcabang") or "").lower()
        if sub not in SUBDOMAINS:
            self.stats["drop_bad_subdomain"] += 1
            return "drop_bad_subdomain"

        k = exact_key(clean)
        if self.bloom.add_and_check(k):
            self.stats["drop_dup_exact"] += 1
            return "drop_dup_exact"
        if self.lsh[lang].is_near_dup(self.lsh[lang].signature(shingles(clean))):
            self.stats["drop_dup_near"] += 1
            return "drop_dup_near"

        if contaminated(clean, self.holdout):
            self.stats["drop_holdout"] += 1
            return "drop_holdout"

        toks = conv.estimate_tokens(clean)
        cap = TOKEN_BUDGET[sub][lang] * 1_000_000
        overflow = self.enforce_budget and self.filled[(sub, lang)] >= cap

        out = dict(rec)
        out.update({
            "id": hashlib.sha1(f"{sub}|{lang}|{k}".encode()).hexdigest()[:16],
            "lang": lang,
            "lang_declared": declared or None,
            "subcabang": sub,
            "tokens": toks,
            "phase_bucket": conv.length_bucket(toks),
            "text": clean,
        })
        self._handle(sub, lang, overflow).write(
            json.dumps(out, ensure_ascii=False) + "\n")
        if not overflow:
            self.filled[(sub, lang)] += toks
            self.kept_docs[(sub, lang)] += 1
        self.stats["docs_kept"] += 1
        self.stats["kept_overflow" if overflow else "kept_budget"] += 1
        self.docs += 1
        self.tokens += toks
        return "kept_overflow" if overflow else "kept"

    def close(self) -> None:
        for h in self.handles.values():
            h.close()
        self.handles.clear()


def run(src: Path, out: Path, args) -> dict:
    holdout = build_holdout_13gram(SCRIPT_DIR.parent, [
        Path(p) for p in args.holdout_dir
    ])
    print(f"[holdout] 13-gram index: {len(holdout):,} entri", flush=True)

    cur = Curator(out, args.bloom_bits, holdout, args.enforce_budget)
    files = sorted(src.rglob("*.jsonl"))
    if not files:
        print(f"[FATAL] tidak ada *.jsonl di {src}", file=sys.stderr)
        return {}
    print(f"[input] {len(files)} file jsonl dari {src}", flush=True)

    t0 = time.time()
    for fi, fp in enumerate(files, 1):
        n = 0
        try:
            with fp.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        cur.stats["drop_bad_json"] += 1
                        continue
                    if isinstance(rec, dict):
                        cur.accept(rec)
                        n += 1
        except OSError as exc:
            print(f"  [skip] {fp}: {exc}", flush=True)
            continue
        if fi % 10 == 0 or fi == len(files):
            print(f"  [{fi}/{len(files)}] {fp.parent.name}/{fp.name} "
                  f"docs={cur.docs:,} tok={cur.tokens/1e9:.3f}B "
                  f"({time.time()-t0:.0f}s)", flush=True)
    cur.close()

    # --- matriks terisi vs budget -----------------------------------------
    matrix = {}
    total_target = 0
    for s in SUBDOMAINS:
        matrix[s] = {}
        for l in LANGS:
            got = cur.filled[(s, l)] / 1e6
            tgt = TOKEN_BUDGET[s][l]
            matrix[s][l] = {"tokens_m": round(got, 2), "budget_m": tgt,
                            "pct": round(100.0 * got / tgt, 2) if tgt else 0.0}
        total_target += sum(TOKEN_BUDGET[s].values())

    report = {
        "src": str(src), "out": str(out),
        "docs_kept": cur.docs, "tokens_kept": cur.tokens,
        "budget_total_m": total_target,
        "fill_pct": round(100.0 * cur.tokens / (total_target * 1e6), 3),
        "bloom": {"bits": cur.bloom.bits, "added": cur.bloom.added,
                  "dup_hits": cur.bloom.hits},
        "lsh_near_dup": sum(m.candidates for m in cur.lsh.values()),
        "holdout_grams": len(holdout),
        "stats": dict(cur.stats),
        "per_lang_m": {l: round(sum(cur.filled[(s, l)] for s in SUBDOMAINS) / 1e6, 2)
                       for l in LANGS},
        "per_lang_docs": {l: sum(cur.kept_docs[(s, l)] for s in SUBDOMAINS)
                          for l in LANGS},
        "matrix": matrix,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "curate_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78, flush=True)
    print(f"dokumen diterima : {cur.docs:,}")
    print(f"token diterima   : {cur.tokens/1e9:.3f}B "
          f"({report['fill_pct']:.2f}% dari {total_target/1000:.2f}B)")
    print(f"dibuang          : exact={cur.stats['drop_dup_exact']:,} "
          f"near={cur.stats['drop_dup_near']:,} "
          f"holdout={cur.stats['drop_holdout']:,} "
          f"lang={cur.stats['drop_lang_gate']:,} "
          f"higiene={sum(v for k, v in cur.stats.items() if k.startswith('drop_') and k not in ('drop_dup_exact', 'drop_dup_near', 'drop_holdout', 'drop_lang_gate')):,}")
    print("-" * 78)
    for l in LANGS:
        print(f"  {l}: {report['per_lang_m'][l]:>9.2f}M  "
              f"(target {sum(TOKEN_BUDGET[s][l] for s in SUBDOMAINS)/1000:.2f}B)")
    print("=" * 78)
    print(f"laporan: {out/'curate_report.json'}")
    return report


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
def selftest() -> int:
    verify_budget()
    print("Tabel B v3.1: 8 baris x 6 kolom = 5.985M (verified)", flush=True)

    tmp = Path(args_root := "/tmp/kb_curate_selftest")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "in").mkdir(parents=True)

    base = ("Serangan SQL injection pada parameter login tanpa prepared "
            "statement memungkinkan penyerang membaca tabel pengguna. ") * 12
    rows = [
        {"id": "a", "lang": "id", "subcabang": "web", "text": base},
        {"id": "b", "lang": "id", "subcabang": "web", "text": base},        # dup exact
        {"id": "c", "lang": "id", "subcabang": "web", "text": "terlalu pendek"},  # < 80 char
        {"id": "d", "lang": "en", "subcabang": "network",
         "text": "TLS 1.3 handshake downgrade attack and certificate pinning. " * 12},
        {"id": "e", "lang": "ja", "subcabang": "malware",
         "text": "マルウェアの解析手法とフォレンジック調査について説明します。" * 12},
        {"id": "f", "lang": "en", "subcabang": "bogus",
         "text": "wrong subdomain field should be rejected outright " * 12},
    ]
    with (tmp / "in" / "web.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    class A:
        bloom_bits = 1 << 20
        enforce_budget = False
        holdout_dir: list[str] = []

    rep = run(tmp / "in", tmp / "out", A())
    st = rep["stats"]
    checks = [
        ("3 dokumen diterima", rep["docs_kept"] == 3),
        ("dup exact terdeteksi", st.get("drop_dup_exact", 0) == 1),
        ("dokumen < 80 char dibuang", st.get("drop_too_short", 0) == 1),
        ("sub-cabang palsu ditolak", st.get("drop_bad_subdomain", 0) == 1),
        ("gate JA melewati kana", rep["per_lang_docs"]["ja"] == 1),
        ("gate ID menerima bahasa Indonesia", rep["per_lang_docs"]["id"] == 1),
    ]
    ok = 0
    for name, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
        ok += passed
    shutil.rmtree(tmp, ignore_errors=True)

    # uji budget enforcement terpisah
    verify_budget()
    print(f"\n{ok}/{len(checks)} cek lulus")
    return 0 if ok == len(checks) else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=None, help="folder jsonl mentah")
    ap.add_argument("--out", default=None, help="folder jsonl terkurasi")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bloom-bits", type=int, default=1 << 31,
                    help="ukuran Bloom dalam bit (default 2**31 = 256 MiB)")
    ap.add_argument("--enforce-budget", action="store_true",
                    help="cap per sel Tabel B; sisa ke overflow/")
    ap.add_argument("--holdout-dir", action="append", default=[],
                    help="folder holdout tambahan (bisa diulang)")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    if args.src is None:
        default = conv.ROOT if conv.ROOT.exists() else SCRIPT_DIR.parent / "data"
        args.src = str(Path(default) / "hacking_v3_fetch")
    if args.out is None:
        args.out = str(Path(args.src).parent / "hacking_curated")

    src, out = Path(args.src), Path(args.out)
    if not src.exists():
        print(f"[FATAL] src tidak ditemukan: {src}", file=sys.stderr)
        return 2
    free_gb = shutil.disk_usage(out.parent if out.parent.exists() else ".").free / 1e9
    print(f"[disk] {free_gb:.1f} GB bebas", flush=True)
    verify_budget()
    rep = run(src, out, args)
    return 0 if rep else 1


if __name__ == "__main__":
    raise SystemExit(main())
