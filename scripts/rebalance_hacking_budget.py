#!/usr/bin/env python3
r"""
rebalance_hacking_budget.py — turunkan anggaran Domain #13 v3.1 dari pool terukur.

Latar
-----
`HACKING_PLAN.md` v3 menetapkan `14.20B` token dari `5D_PLAN.md`, lalu registry
diisi `est_tokens` yang diketik tangan. Audit `2026-12-31`
(`scripts/audit_registry_estimates.py`) mengukur bahwa angka itu
**dilebih-lebihkan `18x`-`41x`** di Stage 1/2/4. Karena itu anggaran v3.1
**diturunkan dari pasokan**, bukan sebaliknya — dan setiap kali sumber
berubah (mis. sitemap terukur, repo diukur ulang), anggaran harus
diturunkan ulang secara deterministik oleh skrip ini, bukan diketik.

Aturan (dipilih pemilik plan, §G.8.3)
------------------------------------
```
plafon kolom (bahasa) = pool terukur bahasa / 1.30      # anti-overfit
plafon baris (sub)    = Tabel A v3 diskalakan ke total
sel                   = iterative proportional fitting
fase                  = Tabel E v3 diskalakan proporsional
```

Yang dihasilkan
---------------
1. `data/hacking_budget_v31.json` — satu sumber kebenaran (matriks, kolom,
   baris, fase, total, epoch).
2. Patch `TOKEN_BUDGET` + `TARGET_TOTAL_M` di `curate_hacking_corpus.py`
   beserta `assert` di `verify_budget()`.
3. Patch `SUBDOMAIN_BUDGETS` / `LANG_BUDGETS` / `PHASE_BUDGETS` +
   `assert` di `convert_hacking_raw_to_supported.py`.
4. Patch `TARGET_TOKENS` di fetcher dan kompresor, plus `verify_phases()`
   tiga-grup di tokenizer.
5. `--emit-md` mencetak Tabel A/B/C/E v3.1 siap tempel ke `HACKING_PLAN.md`.

Pemakaian
---------
    python3 scripts/rebalance_hacking_budget.py                 # hitung + patch
    python3 scripts/rebalance_hacking_budget.py --dry-run       # hitung saja
    python3 scripts/rebalance_hacking_budget.py --emit-md       # cetak markdown
    python3 scripts/rebalance_hacking_budget.py --selftest
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import fetch_hacking_offensive_security_2026 as F  # noqa: E402
import convert_hacking_raw_to_supported as conv   # noqa: E402

LANGS = ("en", "ar", "ko", "ja", "zh", "id")
SUBS = ("exploitation", "malware", "network", "web",
        "forensics", "social", "crypto", "botnet")
LANG_NAME = {"en": "EN", "ar": "AR", "ko": "KO", "ja": "JA",
             "zh": "ZH", "id": "ID"}
SUB_NAME = {
    "exploitation": "1. Exploitation & Binary", "malware": "2. Malware Dev & RE",
    "network": "3. Network & Wireless", "web": "4. Web Exploitation",
    "forensics": "5. Digital Forensics & IR",
    "social": "6. Social Eng & Phishing", "crypto": "7. Cryptanalysis",
    "botnet": "8. Botnet & C&C",
}

# Tabel A v3 (juta token) — bentuk distribusi yang dipertahankan.
SHAPE_A = {"exploitation": 3200, "malware": 2500, "network": 1900, "web": 1700,
           "forensics": 1500, "social": 1300, "crypto": 1200, "botnet": 900}
# Tabel E v3 (juta token) — bentuk distribusi fase yang dipertahankan.
SHAPE_E = [9200, 1290, 820, 680, 580, 630, 610, 390]
# Tabel B v3 — dipakai hanya sebagai titik awal IPF (bentuk sel).
SHAPE_B = {
    "exploitation": dict(en=680, ar=500, ko=550, ja=600, zh=600, id=270),
    "malware":      dict(en=520, ar=340, ko=520, ja=400, zh=500, id=220),
    "network":      dict(en=290, ar=290, ko=370, ja=420, zh=210, id=320),
    "web":          dict(en=190, ar=570, ko=200, ja=210, zh=240, id=290),
    "forensics":    dict(en=290, ar=380, ko=240, ja=260, zh=170, id=160),
    "social":       dict(en=100, ar=460, ko=200, ja=170, zh=90,  id=280),
    "crypto":       dict(en=130, ar=510, ko=150, ja=150, zh=150, id=110),
    "botnet":       dict(en=160, ar=140, ko=210, ja=120, zh=200, id=70),
}
POOL_HEADROOM = 1.30
JSON_PATH = SCRIPT_DIR.parent / "data" / "hacking_budget_v31.json"


# ---------------------------------------------------------------------------
# Hitung
# ---------------------------------------------------------------------------
def measure_pool() -> dict[str, float]:
    """Pool usable per bahasa dari registry (STRONG filter diterapkan)."""
    rates = F.adjacency_rates()
    pool = {l: 0.0 for l in LANGS}
    for src in F.REGISTRY:
        if src.lang not in pool:
            continue
        pool[src.lang] += F.usable_tokens(src, rates) or src.est_tokens
    return pool


def ipf(shape: dict, row: dict, col: dict) -> dict:
    """Iterative proportional fitting ke margin baris/kolom eksak (int)."""
    M = {s: {l: float(shape[s][l]) for l in LANGS} for s in SUBS}
    for _ in range(400):
        for s in SUBS:
            f = row[s] / sum(M[s].values())
            for l in LANGS:
                M[s][l] *= f
        for l in LANGS:
            f = col[l] / sum(M[s][l] for s in SUBS)
            for s in SUBS:
                M[s][l] *= f

    I = {s: {l: int(M[s][l]) for l in LANGS} for s in SUBS}
    rs = {s: row[s] - sum(I[s].values()) for s in SUBS}
    cs = {l: col[l] - sum(I[s][l] for s in SUBS) for l in LANGS}
    # sisa dibagikan sel dengan pecahan terbesar, jaga margin baris & kolom
    cells = sorted(((M[s][l] - I[s][l], s, l) for s in SUBS for l in LANGS),
                   reverse=True)
    while True:
        need = [(f, s, l) for f, s, l in cells if rs[s] > 0 and cs[l] > 0]
        if not need:
            break
        _, s, l = need[0]
        I[s][l] += 1
        rs[s] -= 1
        cs[l] -= 1
    assert sum(sum(v.values()) for v in I.values()) == sum(col.values())
    assert all(sum(I[s].values()) == row[s] for s in SUBS), "margin baris"
    assert all(sum(I[s][l] for s in SUBS) == col[l] for l in LANGS), "margin kolom"
    return I


def build() -> dict:
    pool = measure_pool()
    # plafon kolom: pool / 1.30, dibulatkan ke bawah ke juta
    col = {l: int(pool[l] / POOL_HEADROOM // 1_000_000) for l in LANGS}
    total = sum(col.values())
    # baris: Tabel A diskalakan, sisa ke baris terbesar
    row = {s: int(SHAPE_A[s] * total / sum(SHAPE_A.values())) for s in SUBS}
    row[max(row, key=row.get)] += total - sum(row.values())
    # fase: Tabel E diskalakan, sisa ke fase terakhir
    ph = [int(v * total / sum(SHAPE_E)) for v in SHAPE_E]
    ph[-1] += total - sum(ph)
    assert sum(ph) == total
    I = ipf(SHAPE_B, row, col)
    return {
        "total_m": total, "col": col, "row": row, "phase": ph,
        "matrix": I,
        "pool": {l: round(pool[l]) for l in LANGS},
        "pool_total": round(sum(pool.values())),
        "epoch": round(total * 1_000_000 / sum(pool.values()), 4),
        "pool_over_epoch": round(sum(pool.values()) / (total * 1_000_000), 4),
    }


# ---------------------------------------------------------------------------
# Patch kode
# ---------------------------------------------------------------------------
def _rewrite(path: Path, pairs: list[tuple[str, str]]) -> int:
    s = path.read_text(encoding="utf-8")
    n = 0
    for old, new in pairs:
        if old not in s:
            raise SystemExit(f"[gagal] {path.name}: pola tidak ketemu\n{old[:120]}")
        s = s.replace(old, new, 1)
        n += 1
    path.write_text(s, encoding="utf-8")
    return n


def _replace_func(path: Path, name: str, new_src: str) -> None:
    """Ganti seluruh body `def name(...)` sampai blok pemisah berikutnya."""
    import re
    s = path.read_text(encoding="utf-8")
    pat = re.compile(rf"^def {re.escape(name)}\(.*?\n(?=\n# -|\ndef |\Z)",
                     re.S | re.M)
    m = pat.search(s)
    if not m:
        raise SystemExit(f"[gagal] {path.name}: fungsi {name}() tidak ketemu")
    s = s[:m.start()] + new_src.rstrip("\n") + "\n\n" + s[m.end():]
    path.write_text(s, encoding="utf-8")


def _matrix_py(B: dict) -> str:
    out = []
    for s in SUBS:
        cells = ", ".join(f"{l}={B['matrix'][s][l]}" for l in LANGS)
        out.append(f'    "{s}":'.ljust(20) + f" dict({cells}),")
    return "\n".join(out)


def apply(B: dict) -> list[str]:
    touched = []
    total = B["total_m"]
    total_tok = total * 1_000_000

    # ---- 1. kurator (Tabel B) ------------------------------------------
    p = SCRIPT_DIR / "curate_hacking_corpus.py"
    s = p.read_text(encoding="utf-8")
    import re
    m = re.search(r"(    #\s+en\s+ar\s+ko\s+ja\s+zh\s+id\n)((?:    \"[a-z]+\":.*\n){8})", s)
    if not m:
        raise SystemExit("curate: blok TOKEN_BUDGET tidak ketemu")
    header = "    #                       en    ar    ko    ja    zh    id\n"
    _rewrite(p, [
        (m.group(0), header + _matrix_py(B) + "\n"),
        (re.search(r"TARGET_TOTAL_M = [\d_]+", s).group(0),
         f"TARGET_TOTAL_M = {total:_}"),
    ])
    rows_src = ",\n".join(f'        "{k}": {B["row"][k]}' for k in SUBS)
    cols_src = ", ".join(f'"{l}": {B["col"][l]}' for l in LANGS[:4]) + \
        ",\n                    " + ", ".join(f'"{l}": {B["col"][l]}'
                                             for l in LANGS[4:])
    _replace_func(p, "verify_budget", f"""def verify_budget() -> None:
    rows = {{k: sum(v.values()) for k, v in TOKEN_BUDGET.items()}}
    assert rows == {{
{rows_src},
    }}, rows
    cols = {{l: sum(TOKEN_BUDGET[s][l] for s in SUBDOMAINS) for l in LANGS}}
    assert cols == {{{cols_src}}}, cols
    assert sum(rows.values()) == TARGET_TOTAL_M
    assert sum(cols.values()) == TARGET_TOTAL_M
""")
    touched.append(f"{p.name}: TOKEN_BUDGET + verify_budget() ({total:_}M)")

    # ---- 2. konverter (Tabel A / C / E) --------------------------------
    p = SCRIPT_DIR / "convert_hacking_raw_to_supported.py"
    s = p.read_text(encoding="utf-8")
    def block(name: str) -> tuple[str, str]:
        m = re.search(name + r" = \{\n(?:    \"[a-z]+\": [\d_]+,\s*\n)*\s*\}", s)
        if not m:
            raise SystemExit(f"convert: blok {name} tidak ketemu")
        return m.group(0), name
    old_sub, _ = block("SUBDOMAIN_BUDGETS")
    new_sub = "SUBDOMAIN_BUDGETS = {\n" + "".join(
        f'    "{k}": {B["row"][k] * 1_000_000:_},\n' for k in SUBS) + "}"
    old_lang, _ = block("LANG_BUDGETS")
    new_lang = "LANG_BUDGETS = {\n" + "".join(
        f'    "{l}": {B["col"][l] * 1_000_000:_},\n' for l in LANGS) + "}"
    ph = B["phase"]
    old_ph = re.search(r"PHASE_BUDGETS = \[\n(?:.*\n)*?\]", s).group(0)
    subs_of = {
        "p0_base_4k": ("social", "web", "network", "botnet"),
        "p1_mid_8k": ("exploitation", "crypto"),
        "p2_long_16k": ("malware", "botnet"),
        "p3_long_32k": ("exploitation", "malware"),
        "p4_long_64k": ("botnet", "malware"),
        "p5_long_128k": ("malware", "exploitation"),
        "p6_anneal_16k": ("forensics",),
        "p7_anneal_128k": ("forensics", "exploitation"),
    }
    seqs = [4096, 8192, 16384, 32768, 65536, 131072, 16384, 131072]
    names = list(subs_of)
    new_ph = "PHASE_BUDGETS = [\n" + "".join(
        f'    ("{names[i]}", {seqs[i]:_}, {ph[i] * 1_000_000:_}, '
        f'{subs_of[names[i]]!r}),\n'.replace("'", '"') for i in range(8)) + "]"
    old_assert = re.search(r"assert PHASE_BUDGET_TOTAL == [\d_]+", s).group(0)
    _rewrite(p, [
        (old_sub, new_sub), (old_lang, new_lang),
        (old_ph, new_ph),
        (old_assert, f"assert PHASE_BUDGET_TOTAL == {total_tok:_}"),
    ])
    touched.append(f"{p.name}: SUBDOMAIN/LANG/PHASE + assert")

    # ---- 3. fetcher + kompresor + tokenizer ----------------------------
    _rewrite(SCRIPT_DIR / "fetch_hacking_offensive_security_2026.py", [
        (re.search(r"TARGET_TOKENS = [\d_]+", F.__file__ and
                   (SCRIPT_DIR / "fetch_hacking_offensive_security_2026.py")
                   .read_text(encoding="utf-8")).group(0),
         f"TARGET_TOKENS = {total_tok:_}"),
    ])
    touched.append("fetch: TARGET_TOKENS")
    _rewrite(SCRIPT_DIR / "compress_hacking_corpus.py", [
        (re.search(r"TARGET_TOKENS = [\d_]+",
                   (SCRIPT_DIR / "compress_hacking_corpus.py")
                   .read_text(encoding="utf-8")).group(0),
         f"TARGET_TOKENS = {total_tok:_}"),
    ])
    touched.append("compress: TARGET_TOKENS")

    p = SCRIPT_DIR / "tokenize_hacking_corpus.py"
    mid = sum(ph[1:6])
    tail = ph[6] + ph[7]
    _replace_func(p, "verify_phases", f"""def verify_phases() -> None:
    # v3.1: anggaran fase dihitung oleh `rebalance_hacking_budget.py`;
    # satu sumber kebenaran tetap `conv.PHASE_BUDGETS`.
    total = sum(PHASE_BUDGET.values())
    assert total == conv.PHASE_BUDGET_TOTAL, total
    assert PHASE_BUDGET["p0_base_4k"] == {ph[0] * 1_000_000:_}
    assert sum(PHASE_BUDGET[p] for p in ("p1_mid_8k", "p2_long_16k",
                                         "p3_long_32k", "p4_long_64k",
                                         "p5_long_128k")) == {mid * 1_000_000:_}
    assert (PHASE_BUDGET["p6_anneal_16k"]
            + PHASE_BUDGET["p7_anneal_128k"]) == {tail * 1_000_000:_}
""")
    touched.append("tokenize: verify_phases")
    return touched


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def emit_md(B: dict) -> str:
    I, col, row, ph, total = (B["matrix"], B["col"], B["row"],
                              B["phase"], B["total_m"])
    out = [f"**Tabel C v3.1 — plafon per bahasa (pool `{B['pool_total']/1e9:.3f}B`, "
           f"epoch `{B['epoch']:.3f}x`, pool/epoch `{B['pool_over_epoch']:.3f}x`):**",
           "", "| Bahasa | Pool terukur | Target v3.1 |", "| :--- | ---: | ---: |"]
    for l in LANGS:
        out.append(f"| `{LANG_NAME[l]}` | `{B['pool'][l]/1e9:.3f}B` | "
                   f"**`{col[l]:,}`M** |")
    out += [f"| **TOTAL** | **`{B['pool_total']/1e9:.3f}B`** | "
            f"**`{total:,}`M** |", "",
            "**Tabel B v3.1 — matriks sub-cabang x bahasa (juta token):**", "",
            "| Sub-Cabang | " + " | ".join(f"`{LANG_NAME[l]}`" for l in LANGS)
            + " | **Total** |",
            "| :--- | " + " | ".join("---:" for _ in LANGS) + " | ---: |"]
    for s in SUBS:
        out.append(f"| {SUB_NAME[s]} | "
                   + " | ".join(f"`{I[s][l]:,}`" for l in LANGS)
                   + f" | **`{sum(I[s].values()):,}`** |")
    out.append("| **TOTAL** | " + " | ".join(f"**`{col[l]:,}`**" for l in LANGS)
               + f" | **`{total:,}`** |")
    out += ["", "**Tabel E v3.1 — fase (`4K`-`128K`):**", "",
            "| Fase | v3.1 |", "| :--- | ---: |"]
    for name, v in zip(("p0 base_4k", "p1 mid_8k", "p2 long_16k", "p3 long_32k",
                        "p4 long_64k", "p5 long_128k", "p6 anneal_16k",
                        "p7 anneal_128k"), ph):
        out.append(f"| `{name}` | `{v/1000:.3f}B` |")
    return "\n".join(out)


# ---------------------------------------------------------------------------
def verify_plan_md(B: dict) -> int:
    """Pastikan tabel di `HACKING_PLAN.md` sama persis dengan JSON anggaran."""
    import re
    md = (SCRIPT_DIR.parent / "HACKING_PLAN.md").read_text(encoding="utf-8")
    bad = 0

    def chk(cond: bool, msg: str) -> None:
        nonlocal bad
        if not cond:
            bad += 1
            print(f"  BEDA  {msg}")

    # Tabel C: plafon per bahasa + pool
    for l in LANGS:
        chk(f"**`{B['col'][l]:,}`M**" in md, f"Tabel C {l} = {B['col'][l]:,}M")
        chk(f"`{B['pool'][l]/1e9:.3f}B`" in md, f"pool {l} = {B['pool'][l]/1e9:.3f}B")
    chk(f"**`{B['total_m']:,}`M**" in md, f"Tabel C total = {B['total_m']:,}M")

    # Tabel B: setiap sel
    for s in SUBS:
        cells = "".join(f"`{B['matrix'][s][l]:,}` | " for l in LANGS)
        pat = r"\| \d\. [^|]+\| " + re.escape(cells)
        chk(re.search(pat, md) is not None, f"Tabel B baris {s}")
        chk(f"**`{B['row'][s]:,}`**" in md, f"Tabel A baris {s}")

    # Tabel E: perbandingan v3 vs v3.1
    names = ["p0 base_4k", "p1 mid_8k", "p2 long_16k", "p3 long_32k",
             "p4 long_64k", "p5 long_128k", "p6 anneal_16k", "p7 anneal_128k"]
    for n, v in zip(names, B["phase"]):
        chk(re.search(rf"\| `{re.escape(n)}` \| `[\d.]+B` \| `{v/1000:.3f}B` \|", md)
            is not None, f"Tabel E {n} = {v/1000:.3f}B")

    # header & ringkasan
    chk(f"`{B['total_m']/1000:.3f}B`" in md, f"total {B['total_m']/1000:.3f}B")
    chk(f"`{B['pool_total']/1e9:.3f}B`" in md,
        f"pool total {B['pool_total']/1e9:.3f}B")
    chk(f"`{B['epoch']:.3f}×`" in md, f"epoch {B['epoch']:.3f}x")
    chk(f"`{B['pool_over_epoch']:.3f}×`" in md,
        f"pool/epoch {B['pool_over_epoch']:.3f}x")
    print(f"\n{'HACKING_PLAN.md SELARAS dengan ' + str(JSON_PATH.name) if not bad else f'{bad} angka menyimpang'}")
    return 0 if not bad else 1


def selftest() -> int:
    ok = total = 0

    def chk(c: bool, m: str) -> None:
        nonlocal ok, total
        total += 1
        ok += bool(c)
        print(f"  {'PASS' if c else 'FAIL'}  {m}")

    # IPF pada bentuk kecil yang marginnya diketahui
    shape = {"a": dict(en=10, ar=10), "b": dict(en=10, ar=10)}
    saved_l, saved_s = LANGS, SUBS
    globals()["LANGS"] = ("en", "ar")          # type: ignore[assignment]
    globals()["SUBS"] = ("a", "b")             # type: ignore[assignment]
    try:
        I = ipf(shape, {"a": 30, "b": 10}, {"en": 25, "ar": 15})
        chk(sum(I["a"].values()) == 30 and sum(I["b"].values()) == 10, "margin baris")
        chk(sum(I[s]["en"] for s in "ab") == 25 and
            sum(I[s]["ar"] for s in "ab") == 15, "margin kolom")
        chk(sum(sum(v.values()) for v in I.values()) == 40, "total")
    finally:
        globals()["LANGS"] = saved_l              # type: ignore[assignment]
        globals()["SUBS"] = saved_s              # type: ignore[assignment]

    # fase diskalakan selalu berjumlah total
    ph = [int(v * 400 / sum(SHAPE_E)) for v in SHAPE_E]
    ph[-1] += 400 - sum(ph)
    chk(sum(ph) == 400 and ph[0] == int(9200 * 400 / sum(SHAPE_E)), "fase")

    chk(abs(sum(SHAPE_A.values()) - 14_200) == 0, "Tabel A v3 berjumlah 14.200M")
    chk(sum(SHAPE_E) == 14_200, "Tabel E v3 berjumlah 14.200M")
    chk(POOL_HEADROOM == 1.30, "headroom 1.30")
    print(f"\n{ok}/{total} selftest lulus")
    return 0 if ok == total else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--emit-md", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="cek HACKING_PLAN.md selaras dengan JSON anggaran")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    if args.verify:
        if not JSON_PATH.exists():
            print(f"[gagal] {JSON_PATH} belum ada; jalankan tanpa --verify dulu")
            return 1
        return verify_plan_md(json.loads(JSON_PATH.read_text(encoding="utf-8")))

    B = build()
    print(f"pool terukur : {B['pool_total']/1e9:.4f}B "
          f"({', '.join(f'{l}={B['pool'][l]/1e9:.2f}' for l in LANGS)})")
    print(f"target v3.1  : {B['total_m']:,}M")
    print(f"epoch        : {B['epoch']:.4f}x  (syarat <= 0.80)")
    print(f"pool/epoch   : {B['pool_over_epoch']:.4f}x  (syarat >= 1.30)")
    print()
    print(emit_md(B))

    if args.dry_run:
        print("\n[dry-run] tidak ada file yang diubah")
        return 0

    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(B, indent=1, ensure_ascii=False),
                         encoding="utf-8")
    print(f"\n[budget] {JSON_PATH}")
    for line in apply(B):
        print(f"[patch] {line}")
    print("\nLangkah berikutnya (wajib, kalau angka berubah):")
    print("  1. tempel tabel dari --emit-md ke HACKING_PLAN.md §G.8.3")
    print("  2. python3 scripts/curate_hacking_corpus.py --selftest")
    print("  3. python3 -m py_compile scripts/*.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
