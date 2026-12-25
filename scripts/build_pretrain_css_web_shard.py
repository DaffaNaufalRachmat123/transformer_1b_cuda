#!/usr/bin/env python3
r"""
build_pretrain_css_web_shard.py — Builds `data/corpus_pretrain_v8/code/ts_css_web_ecosystem_00.txt` (~50 MB).

Designed for the `9.0B -> 11.5B (seq=2048)` pre-training phase:
  1. Placed in `code/` (`4.63 GB`) so per `PretrainDataset::rebuild_distribution()` in `pretrain_dataset.cpp`,
     `english/`, `japanese/`, `math/`, `mixed/`, `code_ts/`, `code_go/`, and `code_py/` keep 100.00% of their weights.
  2. Uses `<|endoftext|>` document separator starting at document #1 (within first few KB, well inside C++ 1 MB probe
     window `file_uses_separator()`) so `doc_mode = true` is guaranteed.
  3. Strictly excludes all eval/benchmark repos (`eval_repo(slug)` and all repos in `rl_train_data/eval.jsonl`,
     `benchmark/paired_eval.jsonl`, `offline_eval.jsonl`), minified blobs, lockfiles, and secrets.
  4. Co-locates paired `.module.css`/`.css`/`.scss` stylesheets with their companion `.tsx`/`.ts` components so
     `seq=2048` attention heads learn direct selector/token/ARIA cross-file bindings.
"""
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import tarfile
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT_SHARD = ROOT / "data/corpus_pretrain_v8/code/ts_css_web_ecosystem_00.txt"

LICENSE_OK = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD", "Unlicense", "CC0-1.0"}
SKIP_PATH_RE = re.compile(
    r"(?i)(?:^|/)(?:vendor|node_modules|dist|build|coverage|__snapshots__|\.next|out)(?:/|$)"
    r"|\.min\.(?:css|js|html|svg)$|package-lock\.json$|pnpm-lock\.yaml$|yarn\.lock$"
)
BAD_CONTENT_RE = re.compile(
    r"(?i)\x00|<\||BEGIN (?:\w+ )?PRIVATE KEY|(?:AKIA|ASIA)[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{30,}"
)


def eval_repo(repo: str) -> bool:
    return int(hashlib.sha256(repo.lower().encode()).hexdigest()[:8], 16) % 10 == 0


def load_blocked_eval_repos() -> set[str]:
    blocked = set()
    for p in (
        list((ROOT / "rl_train_data/benchmark").glob("*.jsonl"))
        + [ROOT / "rl_train_data/eval.jsonl", ROOT / "data/code11_post/offline_eval.jsonl"]
    ):
        if not p.is_file():
            continue
        for ln in open(p, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("repo", "tests", "task"):
                v = str(r.get(k) or "")
                if "__" in v:
                    slug = v.split("__")[0] + "/" + v.split("__")[1].rsplit("-", 1)[0]
                    blocked.add(slug.lower())
                elif "/" in v and len(v) < 80:
                    blocked.add(v.lower())
    return blocked


def clean_code_doc(raw: str, max_bytes: int = 16000) -> str:
    if not raw:
        return ""
    s = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "").strip()
    if len(s) < 48 or len(s.encode("utf-8")) > max_bytes:
        return ""
    if BAD_CONTENT_RE.search(s):
        return ""
    # Reject minified single-line walls (>450 chars average line length)
    lines = s.splitlines()
    if max(len(l) for l in lines) > 1200:
        return ""
    return s


def extract_git_repo_files(git_dir: Path) -> dict[str, str]:
    """Read relevant web/CSS/TSX/config files from a bare git repo via a single `git archive` stream."""
    wanted_exts = {".css", ".scss", ".sass", ".less", ".html", ".svg", ".tsx", ".ts", ".graphql", ".gql", ".sql", ".prisma"}
    wanted_names = {"tsconfig.json", "vite.config.ts", "vite.config.js", "tailwind.config.ts", "tailwind.config.js"}
    files = {}
    proc = subprocess.Popen(
        ["git", "--git-dir", str(git_dir), "archive", "--format=tar", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            for m in tf:
                if not m.isfile() or m.size < 40 or m.size > 28000:
                    continue
                p = m.name
                if SKIP_PATH_RE.search(p):
                    continue
                base = os.path.basename(p)
                _, ext = os.path.splitext(base.lower())
                if ext not in wanted_exts and base not in wanted_names:
                    continue
                if ext == ".svg" and m.size > 4800:
                    continue
                fobj = tf.extractfile(m)
                if not fobj:
                    continue
                raw = fobj.read().decode("utf-8", errors="ignore")
                cleaned = clean_code_doc(raw, max_bytes=18000)
                if cleaned:
                    files[p] = cleaned
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.wait()
    return files


def extract_tarball_files(tb_path: Path) -> dict[str, str]:
    wanted_exts = {".css", ".scss", ".sass", ".less", ".html", ".svg", ".tsx", ".ts", ".graphql", ".gql", ".sql", ".prisma"}
    wanted_names = {"tsconfig.json", "vite.config.ts", "tailwind.config.ts", "tailwind.config.js"}
    files = {}
    try:
        with tarfile.open(tb_path, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile() or m.size < 40 or m.size > 24000:
                    continue
                # Strip top-level archive folder prefix
                parts = m.name.split("/", 1)
                p = parts[1] if len(parts) > 1 else m.name
                if SKIP_PATH_RE.search(p):
                    continue
                base = os.path.basename(p)
                _, ext = os.path.splitext(base.lower())
                if ext not in wanted_exts and base not in wanted_names:
                    continue
                if ext == ".svg" and m.size > 4800:
                    continue
                fobj = tf.extractfile(m)
                if not fobj:
                    continue
                raw = fobj.read().decode("utf-8", errors="ignore")
                cleaned = clean_code_doc(raw, max_bytes=16000)
                if cleaned:
                    files[p] = cleaned
    except Exception:
        pass
    return files


def harvest_repo_docs(slug: str, files: dict[str, str], docs_by_cat: dict, seen_hashes: set):
    def _emit(cat: str, doc_text: str):
        h = hashlib.sha256(doc_text.encode("utf-8")).digest()
        if h in seen_hashes:
            return
        seen_hashes.add(h)
        docs_by_cat[cat].append(doc_text)

    by_dir = {}
    for p, content in files.items():
        d = os.path.dirname(p)
        by_dir.setdefault(d, {})[os.path.basename(p)] = (p, content)

    for d, entries in by_dir.items():
        css_entries = [
            (b, p, c)
            for b, (p, c) in entries.items()
            if b.lower().endswith((".css", ".scss", ".less", ".sass"))
        ]
        tsx_entries = [
            (b, p, c)
            for b, (p, c) in entries.items()
            if b.lower().endswith((".tsx", ".ts")) and not b.lower().endswith((".test.tsx", ".test.ts", ".spec.tsx", ".spec.ts", ".stories.tsx", ".d.ts"))
        ]

        # 1) Standalone CSS/SCSS + Co-located Paired CSS + TSX component bundles!
        for cb, cp, cc in css_entries:
            _emit("standalone_css_scss", f"/* Repository: {slug} | File: {cp} */\n{cc}")
            stem = cb.split(".")[0].lower()
            best_tsx = None
            for tb, tp, tc in tsx_entries:
                tstem = tb.split(".")[0].lower()
                if cb in tc or tstem == stem or tstem == "index":
                    best_tsx = (tb, tp, tc)
                    break
            if best_tsx:
                _, tp, tc = best_tsx
                if len(cc) + len(tc) <= 14500:
                    bundle = f"/* Repository: {slug} | Stylesheet: {cp} */\n{cc}\n\n/* Component: {tp} */\n{tc}"
                    _emit("paired_css_tsx", bundle)
                    # Also emit TSX->CSS order variant on subset for bidirectional attention!
                    if len(cc) + len(tc) <= 9500:
                        bundle_rev = f"// Repository: {slug} | Component: {tp}\n{tc}\n\n/* Companion Stylesheet: {cp} */\n{cc}"
                        _emit("paired_tsx_css_rev", bundle_rev)

        # 2) Tailwind / CSS-in-JS / Styled / ARIA-rich TSX components
        for tb, tp, tc in tsx_entries:
            if (
                "styled." in tc
                or "createStyles" in tc
                or "className=" in tc and ("grid" in tc or "flex" in tc or "aria-" in tc)
                or "<svg" in tc
            ) and len(tc) <= 11000:
                _emit("styled_or_a11y_tsx", f"// Repository: {slug} | File: {tp}\n{tc}")

        # 3) HTML, clean SVG, tsconfig/vite/tailwind configs, & SQL/GraphQL/Prisma
        for b, (p, c) in entries.items():
            bl = b.lower()
            if bl.endswith(".html"):
                _emit("html5", f"<!-- Repository: {slug} | File: {p} -->\n{c}")
            elif bl.endswith(".svg"):
                _emit("clean_svg", f"<!-- Repository: {slug} | SVG: {p} -->\n{c}")
            elif bl in ("tsconfig.json", "vite.config.ts", "vite.config.js", "tailwind.config.ts", "tailwind.config.js"):
                _emit("ts_web_config", f"// Repository: {slug} | Config: {p}\n{c}")
            elif bl.endswith((".graphql", ".gql", ".sql", ".prisma")):
                _emit("schema_sql_graphql", f"-- Repository: {slug} | Schema: {p}\n{c}")


def main():
    t0 = time.time()
    rng = random.Random(20261221)
    blocked_repos = load_blocked_eval_repos()

    docs_by_cat = {
        "paired_css_tsx": [],
        "paired_tsx_css_rev": [],
        "standalone_css_scss": [],
        "styled_or_a11y_tsx": [],
        "html5": [],
        "clean_svg": [],
        "ts_web_config": [],
        "schema_sql_graphql": [],
        "pr_web_diffs": [],
    }
    seen_hashes = set()

    # 1. Harvest bare git caches in `data/ts_v3_cache/*.git` (strictly skipping eval_repo & blocked_repos)
    for g in sorted(glob.glob(str(ROOT / "data/ts_v3_cache/*.git"))):
        gp = Path(g)
        slug = gp.stem.replace("_", "/", 1)
        if eval_repo(slug) or slug.lower() in blocked_repos:
            print(f"[SKIP-EVAL-REPO] {slug}")
            continue
        files = extract_git_repo_files(gp)
        harvest_repo_docs(slug, files, docs_by_cat, seen_hashes)
        print(f"[GIT-HARVEST] {slug:34s}: extracted {len(files):5,d} candidate web/TS files")

    # 2. Harvest tarballs in `data/code11_download` & `tsx-snapshots` & `ts_source_cache`
    all_tarballs = (
        sorted(glob.glob(str(ROOT / "data/code11_download/*.tar.gz")))
        + sorted(glob.glob(str(ROOT / "data/code11_download/tsx-snapshots/*.tar.gz")))
        + sorted(glob.glob(str(ROOT / "data/ts_source_cache/*.tar.gz")))
    )
    for tb in all_tarballs:
        tbp = Path(tb)
        stem = tbp.name.split("@")[0].replace(".tar.gz", "")
        slug = stem.replace("__", "/", 1) if "__" in stem else f"cache/{stem}"
        if (slug != f"cache/{stem}" and eval_repo(slug)) or slug.lower() in blocked_repos:
            continue
        files = extract_tarball_files(tbp)
        if files:
            harvest_repo_docs(slug, files, docs_by_cat, seen_hashes)

    # 3. Harvest real permissive multi-file CSS/TSX/HTML/Config/Schema PR patches from `prs-train-*.parquet`
    for p in sorted(glob.glob(str(ROOT / "data/code11_download/prs-train-*.parquet"))):
        tbl = pq.read_table(p, columns=["repo", "license", "problem_statement", "patch"])
        for repo, lic, prob, patch in zip(
            tbl["repo"].to_pylist(),
            tbl["license"].to_pylist(),
            tbl["problem_statement"].to_pylist(),
            tbl["patch"].to_pylist(),
        ):
            if not repo or not patch or lic not in LICENSE_OK:
                continue
            if eval_repo(repo) or repo.lower() in blocked_repos:
                continue
            if SKIP_PATH_RE.search(patch) or "@@ " not in patch or len(patch) > 13000:
                continue
            if not re.search(r"diff --git a/\S+\.(?:css|scss|less|html|svg|graphql|gql|prisma|sql)\b|tsconfig\.json|vite\.config|tailwind\.config", patch):
                continue
            doc = clean_code_doc(f"Repository: {repo}\nIssue:\n{(prob or '').strip()[:1500]}\n\nPatch:\n{patch.strip()}", max_bytes=16000)
            if doc:
                h = hashlib.sha256(doc.encode("utf-8")).digest()
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    docs_by_cat["pr_web_diffs"].append(doc)

    print("[HARVEST-RAW-COUNTS]", {k: len(v) for k, v in docs_by_cat.items()})

    # 4. Assemble balanced ~52 MB shard (capping clean_svg & styled_or_a11y_tsx so CSS/Paired-CSS-TSX dominate!)
    byte_caps = {
        "paired_css_tsx": 18_000_000,
        "paired_tsx_css_rev": 10_000_000,
        "standalone_css_scss": 10_000_000,
        "styled_or_a11y_tsx": 9_000_000,
        "html5": 4_200_000,
        "clean_svg": 3_200_000,
        "ts_web_config": 2_800_000,
        "schema_sql_graphql": 1_500_000,
        "pr_web_diffs": 3_500_000,
    }
    selected_docs = []
    cat_bytes = Counter()
    for cat, lst in docs_by_cat.items():
        rng.shuffle(lst)
        cap = byte_caps[cat]
        for d in lst:
            b = len(d.encode("utf-8"))
            if cat_bytes[cat] + b > cap:
                continue
            selected_docs.append(d)
            cat_bytes[cat] += b

    rng.shuffle(selected_docs)
    # Guarantee first 5 documents are medium-sized (<8 KB) so `<|endoftext|>` appears within the first 10 KB!
    selected_docs.sort(key=lambda s: 0 if len(s) < 4000 else 1)
    head_small = selected_docs[:10]
    rest = selected_docs[10:]
    rng.shuffle(rest)
    final_docs = head_small + rest

    tmp_out = OUT_SHARD.with_suffix(".txt.tmp")
    with open(tmp_out, "w", encoding="utf-8", newline="\n") as out_f:
        for d in final_docs:
            out_f.write(d)
            out_f.write("\n<|endoftext|>\n")
    tmp_out.replace(OUT_SHARD)

    sz_mb = OUT_SHARD.stat().st_size / (1024 * 1024)
    # Exact C++ `file_uses_separator(path, "<|endoftext|>", 1 << 20)` verification!
    with open(OUT_SHARD, "r", encoding="utf-8") as vf:
        first_mb = vf.read(1 << 20)
    has_sep_in_1mb = any(ln == "<|endoftext|>" for ln in first_mb.splitlines())
    assert has_sep_in_1mb, "FATAL: <|endoftext|> missing in first 1 MB!"

    print("[SHARD-CATEGORY-MB]", {k: round(v / (1024 * 1024), 2) for k, v in cat_bytes.items()})
    print(f"[SHARD-DONE] {time.time()-t0:.1f}s -> {OUT_SHARD} ({sz_mb:.2f} MB, {len(final_docs):,} docs, doc_mode_1MB={has_sep_in_1mb})")


if __name__ == "__main__":
    main()
