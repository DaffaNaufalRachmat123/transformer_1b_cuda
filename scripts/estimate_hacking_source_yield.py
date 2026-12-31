#!/usr/bin/env python3
r"""
estimate_hacking_source_yield.py — ukur `est_tokens` dari metadata API.

Masalah yang dipecahkan: registry `fetch_hacking_offensive_security_2026.py`
sebelumnya memakai `est_tokens` yang diketik tangan. Angka itu tidak bisa
dipertanggungjawabkan, dan `--plan` jadi menyesatkan (lihat
`HACKING_PLAN.md` §G.5: pool `5.17B` vs Tabel C `18.47B`).

Skrip ini menurunkan estimasi dari **metadata yang bisa diukur**:

| Sumber | Metadata | Rumus |
| :--- | :--- | :--- |
| GitHub | `api.github.com/repos/{id}` → `size` (KB) | `size_kb * 1024 * 0.55 / 3.6` |
| HuggingFace | `api/datasets/{id}` → `usedStorage` (byte) | `usedStorage * 0.95 / 3.6` |

`0.55` = fraksi byte repo yang berupa teks/kode (sisanya biner, aset, gambar).
`3.6` = byte per token rata-rata terukur (`vocab_10`, §11.3
`HACKING_PLAN_FETCH.md`: `3.4`–`4.2`).

Untuk dataset HF multi-config, `usedStorage` adalah total seluruh config; angka
per-config adalah `usedStorage / n_configs` (mis. `fineweb-2` punya ribuan
config bahasa, jadi satu slice bahasa memang kecil).

Cache
-----
Hasil disimpan di `--cache` (default `data/hacking_source_yield_cache.json`)
supaya rate limit GitHub (`60/jam` tanpa token) tidak terbakar saat skrip
dijalankan berulang.

Pemakaian
---------
    # ukur daftar kandidat repo (satu per baris: owner/nama)
    python3 scripts/estimate_hacking_source_yield.py --repos-file cand.txt

    # ukur dataset HF
    python3 scripts/estimate_hacking_source_yield.py --hf Alibaba-AAIG/alibaba-ctf

    # hasilkan baris registry siap tempel (stage, subdomain, lang, tier)
    python3 scripts/estimate_hacking_source_yield.py --repos-file cand.txt \
        --stage 3 --subdomain exploitation --lang en --tier 1 --emit-S
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE = SCRIPT_DIR.parent / "data" / "hacking_source_yield_cache.json"

UA = "transformer-1b-cuda-yield-estimator/1.0"
TEXT_FRACTION_REPO = 0.55      # sisanya biner / aset / gambar
TEXT_FRACTION_HF = 0.95
BYTES_PER_TOKEN = 3.6          # terukur, vocab_10


def http_json(url: str, timeout: int = 25) -> tuple[int, dict | None]:
    req = urllib.request.Request(url, headers={
        "User-Agent": UA, "Accept": "application/vnd.github+json, application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except Exception:
        return 0, None


def load_cache(p: Path) -> dict:
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cache(p: Path, c: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(c, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# GitHub
# ---------------------------------------------------------------------------
def probe_github(repo: str, cache: dict, refresh: bool = False) -> dict:
    key = f"gh:{repo}"
    if not refresh and key in cache:
        return cache[key]
    status, data = http_json(f"https://api.github.com/repos/{repo}")
    if status == 403:
        return {"repo": repo, "exists": None, "error": "rate_limited"}
    if status != 200 or not data:
        cache[key] = {"repo": repo, "exists": False, "error": f"http_{status}"}
        save_cache(DEFAULT_CACHE, cache)
        return cache[key]
    size_kb = int(data.get("size") or 0)
    est = int(size_kb * 1024 * TEXT_FRACTION_REPO / BYTES_PER_TOKEN)
    rec = {
        "repo": repo,
        "exists": True,
        "size_kb": size_kb,
        "license": ((data.get("license") or {}).get("spdx_id") or "none"),
        "archived": bool(data.get("archived")),
        "stars": int(data.get("stargazers_count") or 0),
        "pushed_at": (data.get("pushed_at") or "")[:10],
        "language": data.get("language"),
        "est_tokens": est,
        "url": data.get("html_url") or f"https://github.com/{repo}",
    }
    cache[key] = rec
    save_cache(DEFAULT_CACHE, cache)
    return rec


# ---------------------------------------------------------------------------
# HuggingFace
# ---------------------------------------------------------------------------
def probe_hf(ds: str, cache: dict, config: str | None = None,
             refresh: bool = False) -> dict:
    key = f"hf:{ds}" + (f"#{config}" if config else "")
    if not refresh and key in cache:
        return cache[key]
    status, data = http_json(f"https://huggingface.co/api/datasets/{ds}")
    if status != 200 or not data:
        cache[key] = {"dataset": ds, "exists": status == 200, "error": f"http_{status}"}
        save_cache(DEFAULT_CACHE, cache)
        return cache[key]
    used = int(data.get("usedStorage") or 0)
    card = data.get("cardData") or {}
    cfgs = card.get("configs") or data.get("configs") or []
    names = [c.get("config_name") if isinstance(c, dict) else c for c in cfgs]
    names = [n for n in names if isinstance(n, str)]
    n_cfg = max(1, len(names))
    share = used / n_cfg if config and n_cfg > 1 else used
    rec = {
        "dataset": ds,
        "config": config,
        "exists": True,
        "gated": data.get("gated"),
        "private": data.get("private"),
        "license": card.get("license") or "unknown",
        "n_configs": n_cfg,
        "used_storage_bytes": used,
        "share_bytes": int(share),
        "est_tokens": int(share * TEXT_FRACTION_HF / BYTES_PER_TOKEN),
        "config_present": (config in names) if config else None,
        "url": f"https://huggingface.co/datasets/{ds}",
    }
    cache[key] = rec
    save_cache(DEFAULT_CACHE, cache)
    return rec


# ---------------------------------------------------------------------------
# Pengukuran nyata (clone shallow -> hitung token teks -> hapus)
# ---------------------------------------------------------------------------
def measure_repo(repo: str, cache: dict, refresh: bool = False,
                 keep: bool = False) -> dict:
    key = f"ghm:{repo}"
    if not refresh and key in cache:
        return cache[key]
    import os
    import shutil
    import subprocess
    import tempfile
    sys.path.insert(0, str(SCRIPT_DIR))
    import convert_hacking_raw_to_supported as conv

    work = Path(tempfile.mkdtemp(prefix="kbmeasure_"))
    dest = work / "r"
    try:
        r = subprocess.run(
            ["git", "clone", "--depth", "1", "--single-branch", "-q",
             f"https://github.com/{repo}", str(dest)],
            capture_output=True, timeout=1800)
        if r.returncode != 0:
            rec = {"repo": repo, "measured": False,
                   "error": r.stderr.decode(errors="replace")[:160]}
        else:
            text_bytes = files = tokens = 0
            for dp, dn, fns in os.walk(dest):
                dn[:] = [d for d in dn if d.lower() not in conv.SKIP_DIRS]
                for fn in fns:
                    p = Path(dp) / fn
                    low, ext = fn.lower(), p.suffix.lower()
                    if low in conv.SKIP_FILENAMES or any(
                            low.endswith(x) for x in conv.SKIP_FILENAME_PATTERNS):
                        continue
                    if ext not in conv.ALL_CONVERTIBLE_EXTS and not (
                            not ext and low in conv.EXTENSIONLESS_NAMES):
                        continue
                    try:
                        if p.stat().st_size > conv.MAX_FILE_BYTES_TEXT:
                            continue
                        raw = p.read_bytes()
                    except OSError:
                        continue
                    if b"\x00" in raw[:4096]:
                        continue
                    txt = raw.decode("utf-8", errors="replace")
                    if len(txt) < conv.MIN_TEXT_CHARS:
                        continue
                    text_bytes += len(txt.encode("utf-8"))
                    files += 1
                    tokens += conv.estimate_tokens(txt)
            rec = {"repo": repo, "measured": True, "files": files,
                   "text_bytes": text_bytes, "tokens": tokens,
                   "worktree_bytes": int(subprocess.run(
                       ["du", "-sk", str(dest)], capture_output=True,
                       text=True).stdout.split()[0]) * 1024
                   if shutil.which("du") else 0}
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
    cache[key] = rec
    save_cache(DEFAULT_CACHE, cache)
    return rec


# ---------------------------------------------------------------------------
# Emisi baris registry
# ---------------------------------------------------------------------------
def emit_source(key: str, stage: int, kind: str, sub: str, lang: str, tier: int,
                est: int, license_: str, url: str, note: str = "") -> str:
    lic = license_.replace('"', "").strip() or "check-card"
    note_part = f',\n      "{note}"' if note else ""
    return (f'    S("{key}", {stage}, "{kind}", "{sub}", "{lang}", {tier}, '
            f'{est:,}, "{lic}",\n      "{url}"{note_part}),')


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos-file", default=None, help="file teks, satu owner/nama per baris")
    ap.add_argument("--repos", nargs="*", default=[], help="daftar repo langsung")
    ap.add_argument("--hf", nargs="*", default=[], help="dataset HF (boleh id#config)")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--min-size-kb", type=int, default=200,
                    help="abaikan repo lebih kecil dari ini (default 200 KB)")
    ap.add_argument("--stage", type=int, default=3)
    ap.add_argument("--subdomain", default="exploitation")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--tier", type=int, default=1)
    ap.add_argument("--emit-S", action="store_true", help="cetak baris registry S(...)")
    ap.add_argument("--measure", action="store_true",
                    help="clone shallow tiap repo, hitung token teks nyata, lalu hapus")
    args = ap.parse_args()

    cache = load_cache(Path(args.cache))
    repos = list(args.repos)
    if args.repos_file:
        p = Path(args.repos_file)
        if not p.exists():
            print(f"[FATAL] file tidak ada: {p}", file=sys.stderr)
            return 2
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                repos.append(ln.split()[0])

    total_est = 0
    rate_limited = 0
    lines = []
    print(f"{'repo':46s} {'size':>9s} {'est':>9s} {'lic':12s} status")
    for r in repos:
        rec = probe_github(r, cache, args.refresh)
        if rec.get("exists") is None:
            print(f"{r:46s} {'-':>9s} {'-':>9s} {'-':12s} RATE LIMITED")
            rate_limited += 1
            continue
        if not rec.get("exists"):
            print(f"{r:46s} {'-':>9s} {'-':>9s} {'-':12s} TIDAK ADA ({rec.get('error')})")
            continue
        size_mb = rec["size_kb"] / 1024
        est = rec["est_tokens"]
        status = "api-est"
        if args.measure:
            m = measure_repo(r, cache, args.refresh)
            if m.get("measured"):
                est = m["tokens"]
                status = f"terukur {m['files']} file"
            else:
                status = f"ukur gagal ({m.get('error','?')[:40]})"
        mark = "" if rec["size_kb"] >= args.min_size_kb else "  (kecil, dilewati)"
        print(f"{r:46s} {size_mb:8.1f}M {est/1e6:8.2f}M "
              f"{rec['license'][:12]:12s} {status}{mark}")
        if rec["size_kb"] < args.min_size_kb:
            continue
        total_est += est
        key = re_key(r)
        lines.append(emit_source(key, args.stage, "github", args.subdomain, args.lang,
                                 args.tier, est, rec["license"],
                                 rec["url"], f"{size_mb:.1f} MB repo"))
        if not args.measure:
            time.sleep(0.3)

    for spec in args.hf:
        ds, _, cfg = spec.partition("#")
        rec = probe_hf(ds, cache, cfg or None, args.refresh)
        if not rec.get("exists"):
            print(f"{ds:46s} {'-':>9s} {'-':>9s} {'-':12s} TIDAK ADA")
            continue
        share_gb = rec["share_bytes"] / 1e9
        print(f"{ds:46s} {share_gb:8.2f}G {rec['est_tokens']/1e6:8.1f}M "
              f"{str(rec['license'])[:12]:12s} gated={rec['gated']} "
              f"cfg={rec['n_configs']}")
        total_est += rec["est_tokens"]
        key = re_key(ds) + (f"_{cfg.split('_')[0]}" if cfg else "")
        lines.append(emit_source(key, args.stage, "hf", args.subdomain, args.lang,
                                 args.tier, rec["est_tokens"],
                                 str(rec["license"]), ds,
                                 f"config={cfg}" if cfg else ""))

    print("-" * 78)
    print(f"total est_tokens terukur: {total_est/1e9:.3f}B dari "
          f"{len(repos)} repo + {len(args.hf)} dataset HF")
    if rate_limited:
        print(f"[WARN] {rate_limited} repo kena rate limit GitHub (60/jam); "
              f"tunggu reset atau pakai token")
    if args.emit_S and lines:
        print("\n# --- baris registry (tempel ke STAGE3/STAGE5) ---")
        for ln in lines:
            print(ln)
    return 0


def re_key(name: str) -> str:
    base = name.split("/")[-1].lower()
    out = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in base)
    return out.strip("_")[:26]


if __name__ == "__main__":
    raise SystemExit(main())
