#!/usr/bin/env python3
r"""
pack_repos_topo_128k.py — Topological Dependency-Ordered Single-Repository 64K-128K Builder
(ZERO Artificial Random Stitching · Genuine Long-Range Code Dependencies).

Instead of concatenating unrelated files, this tool clones ONE real open-source
repository at a time, parses actual cross-file dependencies (`import`, `use`,
`#include`, `mod`, `package:`, `require`), sorts files topologically via Kahn's
algorithm (core definitions/types FIRST -> consumers/screens/tests AFTER), and
emits coherent 64K-128K-token repository documents (or chapter-ordered whole
technical guides for JA/KO/ZH/EN)!

Supports:
  - Rust (tokio, axum, serde, rust-lang/book)
  - Kotlin / Android (android/nowinandroid, android/compose-samples, kotlinx.coroutines)
  - Dart / Flutter (flutter/samples, flutter/packages/go_router, riverpod)
  - Swift / iOS (swift-foundation, swift-composable-architecture, swiftlang/swift-book)
  - C++ / CUDA (NVIDIA/cccl, CppCoreGuidelines)
  - Python (fastapi, pydantic)
  - Lean 4 / Math (mathlib4 coherent submodules)
  - Whole-Module Technical Books in JA / KO / ZH (mdn/translated-content whole Web guides)
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024

CODE_EXTS = {
    ".rs", ".kt", ".kts", ".java", ".dart", ".swift", ".py", ".c", ".h",
    ".cc", ".cpp", ".hpp", ".cu", ".cuh", ".go", ".ts", ".tsx", ".js",
    ".css", ".html", ".lean", ".md", ".toml", ".gradle",
}
SKIP_DIRS = {".git", "node_modules", "target", "build", "dist", ".gradle", "vendor", "Pods", "__pycache__", "assets", "images"}
SKIP_SUFFIXES = (".g.dart", ".freezed.dart", ".min.css", ".min.js", ".lock", ".pb.swift", ".pb.go")

# Regexes to extract referenced module/file stems for topological sorting
RE_IMPORTS = [
    re.compile(r"^\s*#include\s+[\"<]([^\">]+)[\">]", re.M),                # C / C++ / CUDA
    re.compile(r"^\s*(?:pub\s+)?(?:use|mod)\s+([a-zA-Z0-9_:]+)", re.M),     # Rust
    re.compile(r"^\s*import\s+['\"]?([a-zA-Z0-9_./:-]+)['\"]?", re.M),      # Kotlin / Java / Dart / Swift / Python / JS
    re.compile(r"^\s*from\s+([a-zA-Z0-9_.]+)\s+import\b", re.M),            # Python
]

REPOS = [
    ("rust_tokio",       "https://github.com/tokio-rs/tokio.git",                       ["tokio/src", "examples"]),
    ("rust_axum",        "https://github.com/tokio-rs/axum.git",                        ["axum/src", "examples"]),
    ("rust_book_2024",   "https://github.com/rust-lang/book.git",                       ["src"]),
    ("kotlin_nia",       "https://github.com/android/nowinandroid.git",                 ["app", "core", "feature"]),
    ("kotlin_compose",   "https://github.com/android/compose-samples.git",              ["Jetcaster", "JetNews", "Reply"]),
    ("flutter_samples",  "https://github.com/flutter/samples.git",                      ["compass_app", "veggieseasons", "wonderous"]),
    ("flutter_gorouter", "https://github.com/flutter/packages.git",                     ["packages/go_router"]),
    ("swift_tca",        "https://github.com/pointfreeco/swift-composable-architecture.git", ["Sources", "Examples"]),
    ("swift_book_6",     "https://github.com/swiftlang/swift-book.git",                 ["TSPL.docc"]),
    ("python_fastapi",   "https://github.com/fastapi/fastapi.git",                      ["fastapi", "docs/en/docs"]),
    ("cpp_cccl_cuda",    "https://github.com/NVIDIA/cccl.git",                          ["thrust/thrust", "cub/cub/block"]),
    ("lean4_mathlib_alg","https://github.com/leanprover-community/mathlib4.git",        ["Mathlib/Algebra/Group", "Mathlib/Algebra/Ring", "Mathlib/Analysis/Calculus"]),
]


def topo_sort_repo_files(root: Path, files: list[Path]) -> list[Path]:
    """Order files inside ONE repository using Kahn's topological sort on real imports/includes."""
    rels = [f.relative_to(root).as_posix() for f in files]
    stem_to_idxs: dict[str, list[int]] = collections.defaultdict(list)
    for idx, f in enumerate(files):
        stem_to_idxs[f.stem.lower()].append(idx)

    adj: dict[int, set[int]] = collections.defaultdict(set)
    indeg = [0] * len(files)

    for idx, f in enumerate(files):
        try:
            head = f.read_text(encoding="utf-8", errors="ignore")[:4096]
        except Exception:
            continue
        deps: set[int] = set()
        for rx in RE_IMPORTS:
            for m in rx.findall(head):
                token = re.split(r"[/::.\-]", m)[-1].lower()
                if token in stem_to_idxs:
                    for dep_idx in stem_to_idxs[token]:
                        if dep_idx != idx:
                            deps.add(dep_idx)
        for dep_idx in deps:
            if idx not in adj[dep_idx]:
                adj[dep_idx].add(idx)
                indeg[idx] += 1

    # Priority queue (alphabetical tie-breaker; manifest/README/lib/mod files first)
    def priority(i: int) -> tuple[int, str]:
        name = files[i].name.lower()
        rank = 0 if name in ("readme.md", "cargo.toml", "pubspec.yaml", "package.swift", "build.gradle.kts", "lib.rs", "mod.rs", "__init__.py") else 1
        return (rank, rels[i])

    ready = sorted([i for i in range(len(files)) if indeg[i] == 0], key=priority)
    order: list[int] = []
    visited = [False] * len(files)

    while ready:
        cur = ready.pop(0)
        if visited[cur]:
            continue
        visited[cur] = True
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
        ready.sort(key=priority)

    # Append any remaining cycle nodes in deterministic path order
    for i in sorted([i for i in range(len(files)) if not visited[i]], key=priority):
        order.append(i)
    return [files[i] for i in order]


def pack_single_repo(name: str, url: str, subdirs: list[str], out_fh, tmp_root: Path, target_bytes: int = 380_000, min_bytes: int = 120_000) -> tuple[int, int]:
    clone_dir = tmp_root / name
    written = docs = 0
    try:
        cmd = ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(clone_dir)]
        rc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if rc.returncode != 0:
            print(f"  [WARN] clone failed {name}: {rc.stderr.strip()[:120]}", flush=True)
            return 0, 0
        subprocess.run(["git", "-c", "safe.directory=*", "-C", str(clone_dir), "sparse-checkout", "set", *subdirs],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        files: list[Path] = []
        for r, dnames, fnames in os.walk(clone_dir):
            dnames[:] = [d for d in dnames if d not in SKIP_DIRS]
            for fn in fnames:
                if fn.endswith(SKIP_SUFFIXES):
                    continue
                p = Path(r) / fn
                if p.suffix.lower() in CODE_EXTS:
                    files.append(p)
        if not files:
            return 0, 0

        ordered = topo_sort_repo_files(clone_dir, files)
        tree_preview = "\n".join(f"  - {p.relative_to(clone_dir).as_posix()}" for p in ordered[:120])
        header = f"# === REPOSITORY (DEPENDENCY-ORDERED): {name} ({len(ordered)} files) ===\n# File order (core definitions -> consumers):\n{tree_preview}\n"

        cur_parts = [header]
        cur_bytes = len(header.encode("utf-8"))
        for p in ordered:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n").strip()
            except Exception:
                continue
            if len(txt) < 80 or len(txt) > 150_000 or "\x00" in txt:
                continue
            rel = p.relative_to(clone_dir).as_posix()
            piece = f"\n// === FILE: {rel} ===\n{txt}\n"
            pb = len(piece.encode("utf-8"))
            if cur_bytes + pb > target_bytes and cur_bytes >= min_bytes:
                full = "".join(cur_parts) + DOC_SEP
                out_fh.write(full)
                written += len(full.encode("utf-8"))
                docs += 1
                cur_parts = [f"# === REPOSITORY (DEPENDENCY-ORDERED, cont.): {name} ===\n"]
                cur_bytes = len(cur_parts[0].encode("utf-8"))
            cur_parts.append(piece)
            cur_bytes += pb

        if cur_bytes >= min_bytes:
            full = "".join(cur_parts) + DOC_SEP
            out_fh.write(full)
            written += len(full.encode("utf-8"))
            docs += 1
    finally:
        shutil.rmtree(clone_dir, ignore_errors=True)
    print(f"  [REPO-TOPO] {name:18s} -> {written/MB:5.2f} MiB ({docs:3d} x 64K-128K dependency-ordered docs)", flush=True)
    return written, docs


def main() -> int:
    ap = argparse.ArgumentParser(description="Build topological dependency-ordered 64K-128K single-repo code documents.")
    ap.add_argument("--out_dir", type=Path, default=Path(r"D:\transformer_175b_data\corpus_128k_natural"))
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        print(f"=== DRY RUN: {len(REPOS)} topological repos -> {args.out_dir / 'code' / 'repos_topo_128k.txt'} ===")
        for name, url, subs in REPOS:
            print(f"  - {name:18s}: {url} ({subs})")
        return 0

    t0 = time.time()
    out_p = args.out_dir / "code" / "repos_topo_128k.txt"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="topo128k_", dir=r"D:\transformer_175b_data\.tmp"))
    tot_b = tot_d = 0
    try:
        print(f"=== Building Dependency-Ordered Single-Repo 64K-128K Code -> {out_p} ===", flush=True)
        with out_p.open("w", encoding="utf-8", buffering=4 * MB) as fh:
            for name, url, subs in REPOS:
                b, d = pack_single_repo(name, url, subs, fh, tmp_root)
                tot_b += b
                tot_d += d
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"\n=== REPO TOPO PACK COMPLETE in {time.time() - t0:.1f}s: {tot_b/MB:.2f} MiB ({tot_d:,} docs) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
