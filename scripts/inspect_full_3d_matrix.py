#!/usr/bin/env python3
r"""
inspect_full_3d_matrix.py — 100% Zero-Missed-File Full-Scale 3D Auditor
(Context Size [4K, 8K, 16K, 32K, 64K, 128K+] x Domain x 6 Languages [EN, JA, ID, KO, ZH, AR])

Scans:
  Part A: EVERY SINGLE .tok.zst file (ALL 425 files: 332 in corpus_175b + 93 in corpus_50b_ext)
          100% across ALL Zstd frames (read_across_frames=True), verifying .zstidx + Zstd frame
          integrity and classifying EVERY SINGLE DOCUMENT via native scan_tok_u16.exe!
          Checkpoint-resumable per file (JSONL) so USB interruptions never lose work.
  Part B: EVERY SINGLE prepared .txt file across corpus_clean_pilot_98k, corpus_128k_natural,
          fresh_2026_corpus, and sample_data_10mb (handling AV-locked files gracefully).

Outputs:
  - D:\transformer_175b_data\.tmp\scan_425_zst_checkpoint.jsonl  (per-file exact results)
  - D:\transformer_175b_data\.tmp\full_3d_audit_425zst_149txt.json (full aggregated + per-file report)
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import queue
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
import zstandard as zstd

LANGS = ["en", "ja", "id", "ko", "zh", "ar", "other"]
DOMAINS = ["parallel", "code", "math", "cybersec", "science", "prose"]
TIERS = ["4K", "8K", "16K", "32K", "64K", "128K"]

# Calibrated vocab_65k -> vocab_10 (98k) token conversion ratios
RATIO_98_65 = {
    "en": 0.9860, "ja": 0.9558, "id": 0.9206, "ko": 0.9685,
    "zh": 0.9011, "ar": 0.9782, "other": 0.9600,
}
# Calibrated UTF-8 bytes per vocab_10 (98k) token for prepared .txt files
B_PER_TOK98 = {
    "en": 3.643, "ja": 3.752, "id": 4.168, "ko": 3.426,
    "zh": 2.849, "ar": 3.244, "code": 3.040, "math": 3.562,
    "other": 3.500,
}
# Measured 1-to-1 semantic token expansion factors on vocab_10 (EN=1.000x)
FERTILITY_MULT = {
    "en": 1.000, "id": 1.015, "zh": 1.176, "ja": 1.267, "ko": 1.327, "ar": 1.737,
}

ZSTIDX_MAGIC = b"TOKZIDX1"
ZSTIDX_REC_FMT = "<QII"

# ---- Text-file classifier (for Part B: prepared .txt files) ----
EN_STOPS = {
    "the","and","of","to","in","is","that","for","with","was","are","have",
    "this","from","not","which","by","be","on","as","at","or","were","been"
}
ID_STOPS = {
    "yang","dan","dengan","untuk","dari","dalam","pada","tidak","adalah","ini",
    "saya","kamu","atau","oleh","tersebut","dapat","juga","akan","sebagai","menjadi","bahwa","karena"
}
EU_STOPS = {
    "der","die","das","und","ein","eine","les","des","une","est","pour","dans",
    "los","las","del","con","una","para","não","com","uma","van","het","een","của","không"
}
CODE_MARKERS = (
    "#include","function ","return ","struct ","class ","public ","private ",
    "import ","const ","void ","=>","};","nullptr","def ","package ","func ","std::","typedef"
)
MATH_MARKERS = (
    "\\frac","\\begin{","\\sum","\\int","\\sqrt","$$","theorem","lemma",
    "equation","polynomial","derivative","integral","matrix","algebra","calculus","probability",
    "数学","定理","証明","方程式","방정식","정리","수학","方程","证明","معادلة","مبرهنة","رياضيات","persamaan","teorema","matematika"
)
CYBER_MARKERS = (
    "cve-","cwe-","owasp","rfc ","tls ","aes-","sha-256","vulnerability",
    "authentication","encryption","firewall","xss","sql injection","buffer overflow",
    "cybersecurity","malware","penetration","cryptography","ctf","exploit",
    "keamanan siber","kerentanan","脆弱性","セキュリティ","취약점","보안","漏洞","网络安全","ثغرة","الأمن السيبراني"
)
SCI_MARKERS = (
    "arxiv","doi:","abstract","hypothesis","experiment","molecule","quantum",
    "protein","genome","clinical","physics","chemistry","biology","astronomy",
    "algorithm","neural","genetics","neuroscience","thermodynamics",
    "科学","物理","化学","生物","医学","과학","물리","화학","생물","الفيزياء","الكيمياء","الأحياء","fisika","kimia","biologi","penelitian"
)
WORD_RE = re.compile(r"[a-z\u00c0-\u024f\u1e00-\u1eff]{2,10}")


def classify_txt_doc(doc: str, path_hint: str) -> tuple[int, int]:
    """Returns (lang_idx, domain_idx) for a prepared .txt document."""
    n = len(doc)
    sample = doc[:2500] + (doc[n // 2 : n // 2 + 1500] if n > 5000 else "")
    low = sample.lower()
    ph = path_hint.lower()

    # Domain first (respecting explicit folder hints + content markers)
    if "<|translate|>" in sample or "bridges" in ph or "\\mixed\\" in ph or "/mixed/" in ph or "parallel" in ph:
        dom = 0
    elif "cybersec" in ph or "ctf" in ph or "korpus_bahasa" in ph or "asvs" in ph or sum(1 for m in CYBER_MARKERS if m in low) >= 2:
        dom = 3
    elif "\\code\\" in ph or "/code/" in ph or "code_docs" in ph or "repos_topo" in ph or "progit" in ph or sum(1 for m in CODE_MARKERS if m in low) >= 3:
        dom = 1
    elif "\\math\\" in ph or "/math/" in ph or "math_6lang" in ph or sum(1 for m in MATH_MARKERS if m in low) >= 2:
        dom = 2
    elif "\\science\\" in ph or "/science/" in ph or "science_6lang" in ph or "medrag" in ph or "openstax" in ph or sum(1 for m in SCI_MARKERS if m in low) >= 2:
        dom = 4
    else:
        dom = 5

    # Language
    ja = ko = han = ar = oth = lat = ext_lat = 0
    for ch in sample:
        o = ord(ch)
        if (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A): lat += 1
        elif o < 0xC0: continue
        elif (0xC0 <= o <= 0x24F) or (0x1E00 <= o <= 0x1EFF): ext_lat += 1
        elif 0x3040 <= o <= 0x30FF: ja += 1
        elif (0xAC00 <= o <= 0xD7AF) or (0x1100 <= o <= 0x11FF): ko += 1
        elif 0x4E00 <= o <= 0x9FFF: han += 1
        elif 0x0600 <= o <= 0x06FF: ar += 1
        elif (0x0370 <= o <= 0x05FF) or (0x0900 <= o <= 0x109F): oth += 1

    tot = ja + ko + han + ar + oth + lat + ext_lat
    if tot < 10:
        li = 0 if dom == 1 else 6
    elif (ja + han) * 4 >= tot and ja * 12 >= tot:
        li = 1
    elif ko * 4 >= tot:
        li = 3
    elif han * 3 >= tot and ja * 20 < tot:
        li = 4
    elif ar * 3 >= tot:
        li = 5
    elif oth * 4 >= tot:
        li = 6
    elif (lat + ext_lat) * 2 >= tot:
        words = WORD_RE.findall(low)
        en_h = sum(1 for w in words if w in EN_STOPS)
        id_h = sum(1 for w in words if w in ID_STOPS)
        eu_h = sum(1 for w in words if w in EU_STOPS)
        if id_h >= 2 and id_h >= en_h and id_h > eu_h:
            li = 2
        elif en_h >= 2 and en_h >= eu_h:
            li = 0
        elif dom == 1:
            li = 0
        elif eu_h >= 2 or ext_lat * 12 > lat:
            li = 6
        elif id_h > en_h and id_h >= 1:
            li = 2
        elif en_h >= 1:
            li = 0
        else:
            # Fallback to folder hint for short Latin docs
            if "\\indonesian\\" in ph or "_id" in ph: li = 2
            elif "\\english\\" in ph or "_en" in ph: li = 0
            else: li = 6
    else:
        li = 6
    return li, dom


def verify_zstidx(zst_path: Path) -> dict:
    idx_path = zst_path.with_name(zst_path.name.replace(".tok.zst", ".zstidx"))
    if not idx_path.exists():
        return {"present": False, "blocks": 0, "idx_tokens": 0, "idx_ok": False}
    try:
        raw = idx_path.read_bytes()
        if len(raw) < 32 or raw[:8] != ZSTIDX_MAGIC:
            return {"present": True, "blocks": 0, "idx_tokens": 0, "idx_ok": False}
        n_blocks = (len(raw) - 32) // 16
        idx_tokens = 0
        last_end = 0
        for off in range(32, 32 + n_blocks * 16, 16):
            boff, cbytes, ntoks = struct.unpack_from(ZSTIDX_REC_FMT, raw, off)
            idx_tokens += ntoks
            last_end = boff + cbytes
        zsize = zst_path.stat().st_size
        return {
            "present": True,
            "blocks": n_blocks,
            "idx_tokens": idx_tokens,
            "idx_ok": (last_end == zsize and n_blocks > 0),
        }
    except Exception as e:
        return {"present": True, "blocks": 0, "idx_tokens": 0, "idx_ok": False, "err": str(e)}


class NativeWorker:
    """Persistent C# scan_tok_u16.exe worker fed by Python zstandard stream_reader."""

    def __init__(self, exe_path: Path, vocab_path: Path):
        self.proc = subprocess.Popen(
            [str(exe_path), str(vocab_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=1 << 20,
        )
        self.dctx = zstd.ZstdDecompressor()

    def scan_file(self, zst_path: Path) -> dict:
        t0 = time.time()
        idx_info = verify_zstidx(zst_path)
        comp_bytes = zst_path.stat().st_size
        odd = b""
        zstd_ok = True
        err_msg = None
        try:
            with zst_path.open("rb", buffering=8 << 20) as fh:
                with self.dctx.stream_reader(fh, read_across_frames=True, read_size=4 << 20) as r:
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
                        if not chunk:
                            continue
                        self.proc.stdin.write(struct.pack("<i", len(chunk)))
                        self.proc.stdin.write(chunk)
        except Exception as e:
            zstd_ok = False
            err_msg = f"{type(e).__name__}: {e}"

        # Always terminate current file record so worker stays synchronized
        self.proc.stdin.write(struct.pack("<i", 0))
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Native worker died on {zst_path}: {self.proc.stderr.read().decode('utf-8', 'replace')}")
        res = json.loads(line.decode("utf-8"))
        res["path"] = str(zst_path)
        res["file"] = zst_path.name
        res["branch"] = zst_path.parent.name
        res["corpus"] = "corpus_175b" if "corpus_175b" in str(zst_path) else "corpus_50b_ext"
        res["comp_bytes"] = comp_bytes
        res["zstd_ok"] = zstd_ok
        if err_msg:
            res["error"] = err_msg
        res["idx"] = idx_info
        res["token_match_idx"] = (idx_info["idx_tokens"] == res["raw_tokens"]) if idx_info["present"] else None
        res["elapsed_s"] = round(time.time() - t0, 2)
        return res

    def close(self):
        try:
            if self.proc.stdin:
                self.proc.stdin.write(struct.pack("<i", -1))
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def scan_all_prepared_txt(roots: list[tuple[str, Path]]) -> dict:
    """Part B: Full scan of every prepared .txt file (100% docs, exact 3D cube)."""
    doc_cube = [[[0] * 6 for _ in range(6)] for _ in range(7)]
    tok_cube = [[[0] * 6 for _ in range(6)] for _ in range(7)]
    files_report = []
    skipped_locked = []

    for group_name, root in roots:
        if not root.exists():
            continue
        for fp in sorted(root.rglob("*.txt")):
            rel = str(fp.relative_to(root))
            try:
                sz = fp.stat().st_size
                with fp.open("r", encoding="utf-8", errors="replace") as fh:
                    content = fh.read()
            except OSError as e:
                skipped_locked.append({"group": group_name, "path": str(fp), "error": str(e)})
                continue

            if "<|endoftext|>" in content:
                docs = [d.strip() for d in content.split("<|endoftext|>") if d.strip()]
            else:
                docs = [ln.strip() for ln in content.splitlines() if ln.strip()]

            f_docs = [[[0] * 6 for _ in range(6)] for _ in range(7)]
            f_toks = [[[0] * 6 for _ in range(6)] for _ in range(7)]
            max_tok = 0
            for d in docs:
                li, di = classify_txt_doc(d, str(fp))
                bpt = B_PER_TOK98["code"] if di == 1 else (B_PER_TOK98["math"] if di == 2 else B_PER_TOK98[LANGS[li]])
                ntok = max(1, int(round(len(d.encode("utf-8")) / bpt)))
                if ntok > max_tok:
                    max_tok = ntok
                if ntok <= 4096: ti = 0
                elif ntok <= 8192: ti = 1
                elif ntok <= 16384: ti = 2
                elif ntok <= 32768: ti = 3
                elif ntok <= 65536: ti = 4
                else: ti = 5
                f_docs[li][di][ti] += 1
                f_toks[li][di][ti] += ntok
                doc_cube[li][di][ti] += 1
                tok_cube[li][di][ti] += ntok

            files_report.append({
                "group": group_name,
                "rel": rel,
                "path": str(fp),
                "bytes": sz,
                "n_docs": len(docs),
                "max_tok98": max_tok,
                "tier_docs": [sum(f_docs[l][d][t] for l in range(7) for d in range(6)) for t in range(6)],
                "tier_toks": [sum(f_toks[l][d][t] for l in range(7) for d in range(6)) for t in range(6)],
                "lang_toks": {LANGS[l]: sum(f_toks[l][d][t] for d in range(6) for t in range(6)) for l in range(7) if sum(f_toks[l][d][t] for d in range(6) for t in range(6)) > 0},
                "dom_toks": {DOMAINS[d]: sum(f_toks[l][d][t] for l in range(7) for t in range(6)) for d in range(6) if sum(f_toks[l][d][t] for l in range(7) for t in range(6)) > 0},
            })

    return {
        "files_scanned": len(files_report),
        "files_locked_av": skipped_locked,
        "docs_3d": doc_cube,
        "toks98_3d": tok_cube,
        "files": files_report,
    }


def add_cubes(dst, src):
    for l in range(7):
        for d in range(6):
            for t in range(6):
                dst[l][d][t] += src[l][d][t]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2, help="Concurrent USB-gentle workers (default 2)")
    ap.add_argument("--exe", type=Path, default=Path(r"D:\transformer_175b_data\bin\scan_tok_u16.exe"))
    ap.add_argument("--vocab", type=Path, default=Path(r"D:\transformer_175b_data\tokenizer_v10_65k\vocab.txt"))
    ap.add_argument("--checkpoint", type=Path, default=Path(r"D:\transformer_175b_data\.tmp\scan_425_zst_checkpoint.jsonl"))
    ap.add_argument("--out", type=Path, default=Path(r"D:\transformer_175b_data\.tmp\full_3d_audit_425zst_149txt.json"))
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if args.reset and args.checkpoint.exists():
        args.checkpoint.unlink()

    # Collect ALL .tok.zst files from BOTH corpus_175b and corpus_50b_ext
    roots_zst = [
        Path(r"D:\transformer_175b_data\corpus_175b"),
        Path(r"D:\transformer_50b_ext\corpus_50b_ext"),
    ]
    all_zst: list[Path] = []
    for r in roots_zst:
        if r.exists():
            all_zst.extend(sorted(r.rglob("*.tok.zst")))

    print(f"=== FULL-SCALE 3D AUDIT: {len(all_zst)} .tok.zst files + ALL prepared .txt files ===", flush=True)

    # Load resume checkpoint if present
    done_by_path: dict[str, dict] = {}
    if args.checkpoint.exists():
        for ln in args.checkpoint.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                if rec.get("zstd_ok") and rec.get("path"):
                    done_by_path[rec["path"]] = rec
            except Exception:
                continue
    todo = [p for p in all_zst if str(p) not in done_by_path]
    print(f"  Already checkpointed: {len(done_by_path)} / {len(all_zst)} | Remaining: {len(todo)}", flush=True)

    # Scan remaining .tok.zst files using persistent native C# workers
    if todo:
        q: queue.Queue[Path | None] = queue.Queue()
        for p in todo:
            q.put(p)
        n_workers = max(1, min(args.workers, len(todo)))
        for _ in range(n_workers):
            q.put(None)

        write_lock = threading.Lock()
        completed = [len(done_by_path)]
        start_bytes_done = sum(r.get("comp_bytes", 0) for r in done_by_path.values())
        bytes_done = [start_bytes_done]
        total_comp = sum(p.stat().st_size for p in all_zst)
        errors = []

        def worker_fn(wid: int):
            w = NativeWorker(args.exe, args.vocab)
            try:
                while True:
                    p = q.get()
                    if p is None:
                        break
                    try:
                        rec = w.scan_file(p)
                    except Exception as e:
                        rec = {
                            "path": str(p), "file": p.name, "branch": p.parent.name,
                            "corpus": "corpus_175b" if "corpus_175b" in str(p) else "corpus_50b_ext",
                            "comp_bytes": p.stat().st_size, "zstd_ok": False, "error": str(e),
                            "raw_tokens": 0, "doc_tokens": 0, "total_docs": 0,
                            "docs": [[[0]*6 for _ in range(6)] for _ in range(7)],
                            "toks": [[[0]*6 for _ in range(6)] for _ in range(7)],
                            "quality": {},
                        }
                        errors.append(str(p))
                        # Restart crashed worker
                        w.close()
                        w = NativeWorker(args.exe, args.vocab)
                    with write_lock:
                        done_by_path[str(p)] = rec
                        with args.checkpoint.open("a", encoding="utf-8") as cf:
                            cf.write(json.dumps(rec, separators=(",", ":")) + "\n")
                        completed[0] += 1
                        bytes_done[0] += rec.get("comp_bytes", 0)
                        c = completed[0]
                        if c % 10 == 0 or c == len(all_zst) or not rec.get("zstd_ok"):
                            el = time.time() - t_start
                            gb_done = bytes_done[0] / (1024**3)
                            gb_tot = total_comp / (1024**3)
                            new_bytes = bytes_done[0] - start_bytes_done
                            mb_s = (new_bytes / (1024**2)) / max(0.1, el)
                            eta = (gb_tot - gb_done) * 1024 / max(0.1, mb_s)
                            print(
                                f"  [{c:3d}/{len(all_zst)}] {gb_done:6.2f}/{gb_tot:.2f} GB "
                                f"({100*gb_done/max(0.01,gb_tot):5.1f}%) | {mb_s:5.1f} MB/s | ETA {eta/60:.1f}m | "
                                f"last={rec['corpus']}/{rec['branch']}/{rec['file']} ok={rec.get('zstd_ok')} "
                                f"toks={rec.get('raw_tokens',0)/1e6:.1f}M docs={rec.get('total_docs',0):,}",
                                flush=True,
                            )
            finally:
                w.close()

        threads = [threading.Thread(target=worker_fn, args=(i,)) for i in range(n_workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    # Part B: Scan ALL prepared .txt files
    print("\nScanning ALL prepared .txt corpora...", flush=True)
    prepared_res = scan_all_prepared_txt([
        ("pilot_98k", Path(r"D:\transformer_175b_data\corpus_clean_pilot_98k")),
        ("natural_128k", Path(r"D:\transformer_175b_data\corpus_128k_natural")),
        ("fresh_2026", Path(r"D:\transformer_175b_data\fresh_2026_corpus")),
        ("sample_10mb", Path(r"D:\transformer_175b_data\sample_data_10mb")),
    ])
    print(
        f"  Prepared .txt scanned: {prepared_res['files_scanned']} files "
        f"(AV-locked skipped: {len(prepared_res['files_locked_av'])})",
        flush=True,
    )

    # Aggregate ALL 425 .tok.zst results
    zst_records = [done_by_path[str(p)] for p in all_zst if str(p) in done_by_path]
    zst_docs_3d = [[[0] * 6 for _ in range(6)] for _ in range(7)]
    zst_toks65_3d = [[[0] * 6 for _ in range(6)] for _ in range(7)]
    zst_toks98_3d = [[[0] * 6 for _ in range(6)] for _ in range(7)]
    branch_summary: dict[str, dict] = {}
    quality_tot = collections.Counter()
    corrupt_files = []
    idx_mismatch_files = []
    total_raw_toks = 0
    total_docs_zst = 0
    max_doc_global = 0

    for rec in zst_records:
        if not rec.get("zstd_ok"):
            corrupt_files.append(rec["path"])
        if rec.get("token_match_idx") is False:
            idx_mismatch_files.append({"path": rec["path"], "raw": rec["raw_tokens"], "idx": rec["idx"]["idx_tokens"]})
        total_raw_toks += rec.get("raw_tokens", 0)
        total_docs_zst += rec.get("total_docs", 0)
        max_doc_global = max(max_doc_global, rec.get("max_doc_len", 0))
        for k, v in (rec.get("quality") or {}).items():
            quality_tot[k] += v
        add_cubes(zst_docs_3d, rec["docs"])
        add_cubes(zst_toks65_3d, rec["toks"])
        for l in range(7):
            r98 = RATIO_98_65[LANGS[l]]
            for d in range(6):
                for t in range(6):
                    zst_toks98_3d[l][d][t] += int(round(rec["toks"][l][d][t] * r98))

        bkey = f"{rec['corpus']}/{rec['branch']}"
        if bkey not in branch_summary:
            branch_summary[bkey] = {
                "files": 0, "ok_files": 0, "comp_bytes": 0, "raw_tokens": 0, "total_docs": 0,
                "max_doc_len": 0,
                "lang_toks65": [0] * 7,
                "dom_toks65": [0] * 6,
                "tier_toks65": [0] * 6,
                "tier_docs": [0] * 6,
                "quality": collections.Counter(),
            }
        bs = branch_summary[bkey]
        bs["files"] += 1
        if rec.get("zstd_ok"): bs["ok_files"] += 1
        bs["comp_bytes"] += rec.get("comp_bytes", 0)
        bs["raw_tokens"] += rec.get("raw_tokens", 0)
        bs["total_docs"] += rec.get("total_docs", 0)
        bs["max_doc_len"] = max(bs["max_doc_len"], rec.get("max_doc_len", 0))
        for l in range(7):
            for d in range(6):
                for t in range(6):
                    bs["lang_toks65"][l] += rec["toks"][l][d][t]
                    bs["dom_toks65"][d] += rec["toks"][l][d][t]
                    bs["tier_toks65"][t] += rec["toks"][l][d][t]
                    bs["tier_docs"][t] += rec["docs"][l][d][t]
        for k, v in (rec.get("quality") or {}).items():
            bs["quality"][k] += v

    # Convert branch quality counters to dicts
    for bs in branch_summary.values():
        bs["quality"] = dict(bs["quality"])

    # Combined 3D cube (425 .tok.zst + all prepared .txt) in vocab_10 (98k) tokens
    comb_docs_3d = [[[zst_docs_3d[l][d][t] + prepared_res["docs_3d"][l][d][t] for t in range(6)] for d in range(6)] for l in range(7)]
    comb_toks98_3d = [[[zst_toks98_3d[l][d][t] + prepared_res["toks98_3d"][l][d][t] for t in range(6)] for d in range(6)] for l in range(7)]

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t_start, 1),
        "axes": {"langs": LANGS, "domains": DOMAINS, "tiers": TIERS},
        "fertility_mult_vocab10": FERTILITY_MULT,
        "ratio_98_65": RATIO_98_65,
        "zst_summary": {
            "total_files": len(all_zst),
            "files_inspected": len(zst_records),
            "corrupt_files": corrupt_files,
            "idx_mismatch_files": idx_mismatch_files,
            "total_comp_gb": round(sum(r.get("comp_bytes", 0) for r in zst_records) / (1024**3), 3),
            "total_raw_tokens_65k": total_raw_toks,
            "total_docs": total_docs_zst,
            "max_doc_len_65k": max_doc_global,
            "quality_totals": dict(quality_tot),
            "docs_3d": zst_docs_3d,
            "toks65_3d": zst_toks65_3d,
            "toks98_3d": zst_toks98_3d,
            "branches": branch_summary,
        },
        "prepared_txt_summary": prepared_res,
        "combined_3d": {
            "docs_3d": comb_docs_3d,
            "toks98_3d": comb_toks98_3d,
        },
    }
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== AUDIT COMPLETE in {report['elapsed_sec']}s -> {args.out} ===", flush=True)
    print(f"  .tok.zst inspected : {len(zst_records)} / {len(all_zst)} | corrupt={len(corrupt_files)} | idx_mismatch={len(idx_mismatch_files)}", flush=True)
    print(f"  Total raw tokens   : {total_raw_toks:,} ({total_raw_toks/1e9:.3f}B) | docs={total_docs_zst:,} | max_doc={max_doc_global:,}", flush=True)
    print(f"  Prepared .txt files: {prepared_res['files_scanned']} scanned + {len(prepared_res['files_locked_av'])} AV-locked", flush=True)

    # Print concise 3D summary table (Language x Tier in B tokens vocab_10)
    print("\n--- 425 .tok.zst: Language x Context Tier (Billions of vocab_10 tokens) ---", flush=True)
    hdr = f"{'Lang':6s} | " + " | ".join(f"{t:>7s}" for t in TIERS) + " |   TOTAL"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for l, lname in enumerate(LANGS):
        vals = [sum(zst_toks98_3d[l][d][t] for d in range(6)) / 1e9 for t in range(6)]
        print(f"{lname:6s} | " + " | ".join(f"{v:7.3f}" for v in vals) + f" | {sum(vals):7.3f}B", flush=True)

    print("\n--- 425 .tok.zst: Domain x Context Tier (Billions of vocab_10 tokens, 6 langs only) ---", flush=True)
    hdr2 = f"{'Domain':10s} | " + " | ".join(f"{t:>7s}" for t in TIERS) + " |   TOTAL"
    print(hdr2, flush=True)
    print("-" * len(hdr2), flush=True)
    for d, dname in enumerate(DOMAINS):
        vals = [sum(zst_toks98_3d[l][d][t] for l in range(6)) / 1e9 for t in range(6)]
        print(f"{dname:10s} | " + " | ".join(f"{v:7.3f}" for v in vals) + f" | {sum(vals):7.3f}B", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
