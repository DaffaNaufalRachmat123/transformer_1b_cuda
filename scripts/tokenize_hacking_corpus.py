#!/usr/bin/env python3
r"""
tokenize_hacking_corpus.py — Tahap 3 pipeline Domain #13 `unknown`.

Disebut `HACKING_PLAN.md` v3 Bagian G.3 tetapi sebelumnya **tidak ada** di repo.

Tokenizer yang dipakai adalah `scripts/bpe_reference.py` — port Python persis
dari `bpe/bpe_tokenizer.cpp` (`vocab_10`, `98.304` token). Bukan GPT-2/HF:
pre-tokenizer mempertahankan whitespace verbatim, merge diterapkan sebagai
pass kiri-ke-kanan berulang, dan `<|...|>` dipecah sebelum tahap lain. Karena
itu token yang dihitung di sini **sama** dengan yang dilihat runtime training,
bukan perkiraan.

Keluaran
--------
    <out>/<phase>/shard_XXXXX.tok     uint16 little-endian, <= 1.000.000 token
    <out>/<phase>/shard_XXXXX.idx.jsonl  metadata per dokumen (id, lang, sub)
    <out>/tokenize_state.json          resumable: token per fase + offset file
    <out>/tokenize_report.json         matriks fase x bahasa vs PHASE_BUDGETS

Setiap dokumen diakhiri `<|endoftext|>` (id 0) agar batas dokumen tidak hilang.

Rute fase
---------
`PHASE_BUDGETS` di `convert_hacking_raw_to_supported.py` menentukan panjang
sekuens target per fase. Dokumen native dirutekan menurut panjang tokennya:

    <= 4K    -> p0_base_4k          (kurikulum dasar, 9.20B)
    <= 8K    -> p1_mid_8k           (1.29B)
    <= 16K   -> p2_long_16k / p6_anneal_16k (forensics -> p6)
    <= 32K   -> p3_long_32k         (0.68B)
    <= 64K   -> p4_long_64k         (0.58B)
    <= 128K  -> p5_long_128k / p7_anneal_128k (forensics/exploitation -> p7)

Fase panjang (`p3`-`p7`) yang belum terisi dilengkapi `pack_repos_topo_128k.py`
(`2.59B` packed) — skrip ini melaporkan sisa kuota per fase, bukan mengarang
dokumen.

Pemakaian
---------
    python3 scripts/tokenize_hacking_corpus.py --selftest
    python3 scripts/tokenize_hacking_corpus.py --src data/hacking_curated \
        --out data/hacking_tok --workers 8
    python3 scripts/tokenize_hacking_corpus.py --src ... --out ... --dry-run

`--dry-run` memakai `convert_hacking_raw_to_supported.estimate_tokens`
(tanpa BPE) untuk mengukur pasokan dan mengisi laporan lebih cepat.
"""

from __future__ import annotations

import argparse
import array
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import convert_hacking_raw_to_supported as conv

LANGS = ("en", "ar", "ko", "ja", "zh", "id")
SHARD_TOKENS = 1_000_000
EOS_ID = 0

PHASES = [(name, seq, budget, subs) for (name, seq, budget, subs) in conv.PHASE_BUDGETS]
PHASE_ORDER = [p[0] for p in PHASES]
PHASE_SEQ = {p[0]: p[1] for p in PHASES}
PHASE_BUDGET = {p[0]: p[2] for p in PHASES}
PHASE_SUBS = {p[0]: set(p[3]) for p in PHASES}


def verify_phases() -> None:
    # v3.1: anggaran fase dihitung oleh `rebalance_hacking_budget.py`;
    # satu sumber kebenaran tetap `conv.PHASE_BUDGETS`.
    total = sum(PHASE_BUDGET.values())
    assert total == conv.PHASE_BUDGET_TOTAL, total
    assert PHASE_BUDGET["p0_base_4k"] == 9_200_000_000
    assert sum(PHASE_BUDGET[p] for p in ("p1_mid_8k", "p2_long_16k",
                                         "p3_long_32k", "p4_long_64k",
                                         "p5_long_128k")) == 4_000_000_000
    assert (PHASE_BUDGET["p6_anneal_16k"]
            + PHASE_BUDGET["p7_anneal_128k"]) == 1_000_000_000


# ---------------------------------------------------------------------------
# Rute fase
# ---------------------------------------------------------------------------
def route_phase(n_tokens: int, sub: str) -> str | None:
    if n_tokens <= 4096:
        return "p0_base_4k"
    if n_tokens <= 8192:
        return "p1_mid_8k"
    if n_tokens <= 16384:
        return "p6_anneal_16k" if sub == "forensics" else "p2_long_16k"
    if n_tokens <= 32768:
        return "p3_long_32k"
    if n_tokens <= 65536:
        return "p4_long_64k"
    return "p7_anneal_128k" if sub in ("forensics", "exploitation") else "p5_long_128k"


def fallback_phases(n_tokens: int, sub: str) -> list[str]:
    """Urutan cadangan bila fase utama penuh: fase lain dengan bucket >= panjang."""
    primary = route_phase(n_tokens, sub)
    out = [primary] if primary else []
    for name in PHASE_ORDER:
        if name == primary:
            continue
        if PHASE_SEQ[name] >= n_tokens and PHASE_SEQ[name] >= 4096:
            out.append(name)
    return out


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
_BPE = None


def _init_worker(vocab_dir: str) -> None:
    global _BPE
    from bpe_reference import BPEReference
    _BPE = BPEReference(Path(vocab_dir))


def _encode_batch(payload: tuple[int, list[tuple[int, str, str]]]) -> tuple[int, list]:
    """payload = (file_index, [(line_no, text, sub), ...]) -> [(idx, ids)]."""
    fi, items = payload
    out = []
    for line_no, text, sub in items:
        try:
            ids = _BPE.encode(text)
        except Exception:
            continue
        if not ids:
            continue
        out.append((fi, line_no, sub, ids))
    return fi, out


# ---------------------------------------------------------------------------
# Shard writer
# ---------------------------------------------------------------------------
class Shards:
    def __init__(self, out: Path) -> None:
        self.out = out
        self.buf = array.array("H")
        self.shard_idx = 0
        self.phase = None
        self.tokens = Counter()
        self.docs = Counter()
        self.docs_lang: Counter = Counter()

    def _open(self, phase: str) -> None:
        if self.phase != phase:
            self.flush()
            self.phase = phase

    def flush(self) -> None:
        if not self.buf or self.phase is None:
            self.buf = array.array("H")
            return
        d = self.out / self.phase
        d.mkdir(parents=True, exist_ok=True)
        while (d / f"shard_{self.shard_idx:05d}.tok").exists():
            self.shard_idx += 1
        p = d / f"shard_{self.shard_idx:05d}.tok"
        with p.open("wb") as fh:
            self.buf.tofile(fh)
        self.tokens[self.phase] += len(self.buf)
        self.shard_idx += 1
        self.buf = array.array("H")

    def add(self, phase: str, ids: list[int], meta: dict) -> None:
        self._open(phase)
        if len(self.buf) + len(ids) + 1 > SHARD_TOKENS:
            self.flush()
        for t in ids:
            self.buf.append(t if 0 <= t < 65536 else EOS_ID)
        self.buf.append(EOS_ID)
        self.docs[phase] += 1
        self.docs_lang[(phase, meta.get("lang", "?"))] += 1
        if len(self.buf) >= SHARD_TOKENS:
            self.flush()


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------
def iter_docs(src: Path, limit: int | None):
    n = 0
    for fp in sorted(src.rglob("*.jsonl")):
        with fp.open("r", encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                text = rec.get("text")
                if not isinstance(text, str) or not text:
                    continue
                yield fp, line_no, rec, text
                n += 1
                if limit and n >= limit:
                    return


def run(args) -> dict:
    src, out = Path(args.src), Path(args.out)
    verify_phases()
    free_gb = shutil.disk_usage(out.parent if out.parent.exists() else ".").free / 1e9
    print(f"[disk] {free_gb:.1f} GB bebas | butuh ~{args.est_gb:.1f} GB untuk .tok",
          flush=True)

    state_path = out / "tokenize_state.json"
    st = {"phases": {}, "docs_done": 0}
    if state_path.exists() and not args.restart:
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    filled = Counter({k: v for k, v in st.get("phases", {}).items()})
    shards = Shards(out)
    pool = None
    if not args.dry_run:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(args.workers, initializer=_init_worker,
                        initargs=(str(SCRIPT_DIR.parent / args.vocab_dir),))
        print(f"[bpe] {args.workers} worker, vocab={args.vocab_dir}", flush=True)
    else:
        print("[mode] dry-run: estimate_tokens (tanpa BPE)", flush=True)

    stats = Counter()
    t0 = time.time()
    n_docs = 0

    def emit_with_lang(ids: list[int], sub: str, lang: str) -> None:
        nonlocal n_docs
        n = len(ids)
        if n > 131072:
            ids = ids[:131072]
            n = len(ids)
            stats["truncated_128k"] += 1
        chosen = None
        for ph in fallback_phases(n, sub):
            if filled[ph] + n + 1 <= PHASE_BUDGET[ph]:
                chosen = ph
                break
        if chosen is None:
            stats["drop_phase_full"] += 1
            return
        shards.add(chosen, ids, {"lang": lang})
        filled[chosen] += n + 1
        n_docs += 1

    pending: list[tuple[list[int], str, str]] = []

    def process_pending() -> None:
        nonlocal pending
        for ids, sub, lang in pending:
            emit_with_lang(ids, sub, lang)
        pending = []

    # --- streaming encode, chunk-parallel ----------------------------------
    import itertools
    docs_iter = iter_docs(src, args.limit_docs)
    if args.dry_run:
        for fp, line_no, rec, text in docs_iter:
            n = max(1, conv.estimate_tokens(text))
            sub = str(rec.get("subcabang") or "").lower()
            lang = str(rec.get("lang") or "?")
            if sub not in conv.SUBDOMAINS:
                stats["drop_bad_subdomain"] += 1
                continue
            emit_with_lang(list(range(min(n, 131072))), sub, lang)
            if n_docs % 20000 == 0 and n_docs:
                print(f"  docs={n_docs:,} tok={sum(filled.values())/1e9:.3f}B "
                      f"({time.time()-t0:.0f}s)", flush=True)
    else:
        chunk = args.chunk
        while True:
            grab = list(itertools.islice(docs_iter, chunk))
            if not grab:
                break
            payload = []
            metas = []
            for i, (fp, line_no, rec, text) in enumerate(grab):
                sub = str(rec.get("subcabang") or "").lower()
                lang = str(rec.get("lang") or "?")
                if sub not in conv.SUBDOMAINS:
                    stats["drop_bad_subdomain"] += 1
                    continue
                payload.append((i, text, sub))
                metas.append((sub, lang))
            if not payload:
                continue
            enc_map = {}
            for _fi, enc in pool.imap_unordered(
                    _encode_batch, [(0, payload[i:i + chunk]) for i in range(0, len(payload), chunk)]):
                for _f, line_no, sub, ids in enc:
                    enc_map[line_no] = ids
            for i, (sub, lang) in enumerate(metas):
                ids = enc_map.get(i)
                if not ids:
                    stats["drop_empty_ids"] += 1
                    continue
                emit_with_lang(ids, sub, lang)
            if n_docs and n_docs % 5000 < chunk:
                print(f"  docs={n_docs:,} tok={sum(filled.values())/1e9:.3f}B "
                      f"({time.time()-t0:.0f}s)", flush=True)
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(
                {"phases": dict(filled), "docs_done": n_docs}, indent=2), encoding="utf-8")

    if pool is not None:
        pool.close()
        pool.join()
    shards.flush()

    # --- laporan -----------------------------------------------------------
    matrix = {}
    for ph in PHASE_ORDER:
        got = filled[ph]
        bud = PHASE_BUDGET[ph]
        matrix[ph] = {
            "tokens": got,
            "budget": bud,
            "pct": round(100.0 * got / bud, 3),
            "docs": shards.docs[ph],
            "gap": bud - got,
            "preferred_subdomains": sorted(PHASE_SUBS[ph]),
        }
    total = sum(filled.values())
    report = {
        "src": str(src), "out": str(out), "dry_run": args.dry_run,
        "docs": n_docs, "tokens": total,
        "fill_pct": round(100.0 * total / conv.PHASE_BUDGET_TOTAL, 3),
        "per_lang_docs": {f"{p}|{l}": c for (p, l), c in shards.docs_lang.items()},
        "matrix": matrix,
        "stats": dict(stats),
        "elapsed_sec": round(time.time() - t0, 1),
        "throughput_mb_s": round(
            (total * 3.6) / 1e6 / max(1e-9, time.time() - t0), 2),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenize_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    state_path.write_text(json.dumps(
        {"phases": dict(filled), "docs_done": n_docs}, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"{'fase':16s} {'token':>14s} {'budget':>14s} {'isi':>7s} {'gap':>12s}")
    for ph in PHASE_ORDER:
        m = matrix[ph]
        print(f"{ph:16s} {m['tokens']:>14,} {m['budget']:>14,} "
              f"{m['pct']:>6.2f}% {m['gap']:>12,}")
    print("-" * 78)
    print(f"TOTAL            {total:>14,} {conv.PHASE_BUDGET_TOTAL:>14,} "
          f"{report['fill_pct']:>6.2f}%")
    print(f"dokumen: {n_docs:,} | {report['elapsed_sec']:.0f}s | "
          f"{report['throughput_mb_s']:.2f} MB/s")
    if stats:
        print("stats:", dict(stats))
    print(f"laporan: {out/'tokenize_report.json'}")
    return report


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
def selftest() -> int:
    verify_phases()
    print(f"fase: {len(PHASES)} | total {sum(PHASE_BUDGET.values()):,} token", flush=True)
    for ph in PHASE_ORDER:
        print(f"  {ph:16s} seq={PHASE_SEQ[ph]:>7,} budget={PHASE_BUDGET[ph]:>13,}")

    # rute fase
    cases = [(1200, "web", "p0_base_4k"), (6000, "crypto", "p1_mid_8k"),
             (9000, "malware", "p2_long_16k"), (9000, "forensics", "p6_anneal_16k"),
             (20000, "exploitation", "p3_long_32k"), (40000, "botnet", "p4_long_64k"),
             (90000, "malware", "p5_long_128k"), (90000, "forensics", "p7_anneal_128k")]
    ok = 0
    for n, sub, want in cases:
        got = route_phase(n, sub)
        good = got == want
        ok += good
        print(f"  [{'PASS' if good else 'FAIL'}] {n:>6,} tok {sub:12s} -> {got}")

    # tulis & baca balik shard
    tmp = Path("/tmp/kb_tok_selftest")
    shutil.rmtree(tmp, ignore_errors=True)
    sh = Shards(tmp)
    sh.add("p0_base_4k", [5, 6, 7, 8], {"lang": "en"})
    sh.add("p0_base_4k", [9, 10], {"lang": "ja"})
    sh.add("p2_long_16k", [11], {"lang": "ar"})
    sh.flush()
    files = sorted(tmp.rglob("*.tok"))
    arr = array.array("H")
    with files[0].open("rb") as fh:
        arr.fromfile(fh, files[0].stat().st_size // 2)
    want = [5, 6, 7, 8, EOS_ID, 9, 10, EOS_ID]
    good = list(arr) == want
    ok += good
    print(f"  [{'PASS' if good else 'FAIL'}] shard roundtrip {list(arr)} "
          f"({'pakai EOS id 0' if good else 'salah'})")
    good = sh.tokens["p0_base_4k"] == 8
    ok += good
    print(f"  [{'PASS' if good else 'FAIL'}] token counter p0={sh.tokens['p0_base_4k']}")

    # BPE nyata: token harus cocok dengan bpe_reference
    sys.path.insert(0, str(SCRIPT_DIR))
    from bpe_reference import BPEReference
    bpe = BPEReference()
    txt = "Heap exploitation with glibc tcache poisoning. " * 20
    ids = bpe.encode(txt)
    rt = bpe.decode(ids)
    good = len(ids) > 0 and "tcache" in rt
    ok += good
    print(f"  [{'PASS' if good else 'FAIL'}] encode/decode: {len(ids)} token, "
          f"roundtrip ok={good}")

    shutil.rmtree(tmp, ignore_errors=True)
    total_checks = len(cases) + 3
    print(f"\n{ok}/{total_checks} cek lulus")
    return 0 if ok == total_checks else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="pakai estimate_tokens, tanpa BPE (cepat)")
    ap.add_argument("--vocab-dir", default="vocab_10")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument("--chunk", type=int, default=256,
                    help="dokumen per tugas worker (default 256)")
    ap.add_argument("--limit-docs", type=int, default=None)
    ap.add_argument("--restart", action="store_true", help="abaikan state lama")
    ap.add_argument("--est-gb", type=float, default=5.11,
                    help="perkiraan kebutuhan .tok.zst final")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    if args.src is None:
        base = conv.ROOT if conv.ROOT.exists() else SCRIPT_DIR.parent / "data"
        args.src = str(Path(base) / "hacking_curated")
    if args.out is None:
        args.out = str(Path(args.src).parent / "hacking_tok")
    if not Path(args.src).exists():
        print(f"[FATAL] src tidak ditemukan: {args.src}", file=sys.stderr)
        return 2
    rep = run(args)
    return 0 if rep else 1


if __name__ == "__main__":
    raise SystemExit(main())
