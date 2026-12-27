#!/usr/bin/env python3
"""
fetch_all_code_latest_2026.py — Modular 3-Tier All-Code Data Fetcher (Zero Distillation)
for Tier A 1.37B (V=98,304, 180B budget).

Covers ALL 14+ stacks up to their latest living versions (2025-2026):
  NEW STACKS (12.0B target):
    - rust       : Rust Edition 2024 / 1.85+ (Book, Reference, Nomicon, RBE, std/tokio/serde/axum, Stack-Edu/v2)
    - kotlin     : Kotlin 2.x K2 + Android Jetpack Compose M3 (kotlin-web-site, compose-samples, nowinandroid, androidx, KStack)
    - flutter    : Dart 3.x + Flutter 3.x Impeller (flutter/website, samples, flutter/flutter, dart-lang, riverpod/bloc, Stack-v2)
    - swift      : Swift 6 Strict Concurrency + SwiftUI/@Observable (swift-book, swift-evolution, migration-guide, stdlib/TCA, Stack-v2)
    - web        : HTML Living Standard + Modern CSS (mdn/content, mdn/translated-content, whatwg/html, w3c/csswg-drafts, tailwind/radix, Stack-Edu/v2)
  EXISTING STACK REFRESH (4.0B target):
    - python     : Python 3.13-3.14 (cpython Doc/Lib, fastapi, pydantic, ruff)
    - cpp_llvm   : C++23/26, C23, LLVM/Clang, CUDA CCCL (CppCoreGuidelines, llvm-project docs, NVIDIA/cccl)
    - go         : Go 1.24-1.25 (golang/website, golang/go doc/std)
    - java       : Java 21-25 LTS (openjdk/jdk doc, spring-boot docs)
    - ts_js      : ES2025 / TypeScript 5.x (TypeScript-Website, nodejs doc, react.dev)
    - sql_lean   : PostgreSQL 17/18 + Lean 4 / Mathlib4

Tiers:
  --tier docs       : Tier 2 — Official living GitHub docs, specs & samples (no gated auth, fastest, 3x-5x annealing upsample)
  --tier ecosystem  : Tier 3 — Official MIT/Apache-2.0 core libraries & stdlib (shallow git clone + filter)
  --tier hf         : Tier 1 — High-volume HuggingFace streaming (Stack-Edu, JetBrains/KStack, The Stack v2 dedup)
  --tier all        : Run docs -> ecosystem -> hf

Output format:
  Clean UTF-8 .txt shards separated by "\n<|endoftext|>\n" compatible with PretrainDataset & BPEEncoder (V=98,304).
"""

from __future__ import annotations

import argparse
import hashlib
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

# Extensions allowed per stack when walking GitHub repos
CODE_EXTS = {
    ".rs", ".kt", ".kts", ".java", ".dart", ".swift", ".html", ".htm", ".css", ".scss",
    ".py", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".cuh", ".cu", ".go", ".ts", ".tsx",
    ".js", ".mjs", ".sql", ".lean", ".md", ".mdx", ".rst", ".adoc", ".toml", ".yaml", ".yml", ".xml",
}

SKIP_DIR_NAMES = {
    ".git", "node_modules", "target", "build", "dist", ".gradle", ".dart_tool",
    "Pods", "DerivedData", "__pycache__", ".venv", "vendor", "third_party", "testdata",
    "fixtures", "snapshots", "assets", "images", "fonts", "icons",
}

SKIP_FILE_SUFFIXES = (
    ".g.dart", ".freezed.dart", ".gr.dart", ".min.css", ".min.js", ".bundle.js",
    ".pb.swift", ".pb.go", ".pb.cc", ".pb.h", ".generated.kt", ".lock",
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "Cargo.lock", "pubspec.lock",
)

SKIP_EXACT_NAMES = {
    "R.java", "BuildConfig.java", "GeneratedPluginRegistrant.java",
    "404.html", ".lefthook.yml", ".coderabbit.yaml", ".coderabbit.yml",
}

# ---------------------------------------------------------------------------
# Curated 2025-2026 Source Registry (100% Open / Zero Distillation)
# ---------------------------------------------------------------------------
STACKS: dict[str, dict] = {
    "rust": {
        "quota_tokens_b": 2.6,
        "docs_repos": [
            ("https://github.com/rust-lang/book.git", ["src"]),
            ("https://github.com/rust-lang/reference.git", ["src"]),
            ("https://github.com/rust-lang/nomicon.git", ["src"]),
            ("https://github.com/rust-lang/rust-by-example.git", ["src"]),
            ("https://github.com/rust-lang/edition-guide.git", ["src"]),
        ],
        "ecosystem_repos": [
            ("https://github.com/tokio-rs/tokio.git", ["tokio/src", "examples"]),
            ("https://github.com/serde-rs/serde.git", ["serde/src"]),
            ("https://github.com/tokio-rs/axum.git", ["axum/src", "examples"]),
            ("https://github.com/clap-rs/clap.git", ["examples", "clap_builder/src"]),
        ],
        "hf_sources": [
            {"repo": "HuggingFaceTB/stack-edu", "config": "Rust", "text_col": "text"},
            {"repo": "bigcode/the-stack-v2-dedup", "data_dir": "data/Rust", "text_col": "content"},
        ],
    },
    "kotlin": {
        "quota_tokens_b": 2.6,
        "docs_repos": [
            ("https://github.com/JetBrains/kotlin-web-site.git", ["docs/topics"]),
            ("https://github.com/android/compose-samples.git", ["."]),
            ("https://github.com/android/nowinandroid.git", ["app", "core", "feature", "docs"]),
            ("https://github.com/android/snippets.git", ["compose", "kotlin"]),
        ],
        "ecosystem_repos": [
            ("https://github.com/Kotlin/kotlinx.coroutines.git", ["kotlinx-coroutines-core/common/src", "docs"]),
            ("https://github.com/ktorio/ktor.git", ["ktor-server", "ktor-client"]),
            ("https://github.com/coil-kt/coil.git", ["coil-compose/src", "docs"]),
        ],
        "hf_sources": [
            {"repo": "JetBrains/KStack", "config": None, "text_col": "content"},
            {"repo": "bigcode/the-stack-v2-dedup", "data_dir": "data/Kotlin", "text_col": "content"},
        ],
    },
    "flutter": {
        "quota_tokens_b": 2.2,
        "docs_repos": [
            ("https://github.com/flutter/website.git", ["src/content"]),
            ("https://github.com/flutter/samples.git", ["."]),
            ("https://github.com/dart-lang/site-www.git", ["src/content"]),
        ],
        "ecosystem_repos": [
            ("https://github.com/flutter/flutter.git", ["packages/flutter/lib/src/widgets", "packages/flutter/lib/src/material", "examples"]),
            ("https://github.com/flutter/packages.git", ["packages/go_router/lib", "packages/go_router/example", "packages/animations/lib"]),
            ("https://github.com/rrousselGit/riverpod.git", ["packages/riverpod/lib", "website/docs"]),
        ],
        "hf_sources": [
            {"repo": "bigcode/the-stack-v2-dedup", "data_dir": "data/Dart", "text_col": "content"},
        ],
    },
    "swift": {
        "quota_tokens_b": 2.2,
        "docs_repos": [
            ("https://github.com/swiftlang/swift-book.git", ["TSPL.docc"]),
            ("https://github.com/swiftlang/swift-evolution.git", ["proposals"]),
            ("https://github.com/swiftlang/swift-migration-guide.git", ["Guide.docc"]),
        ],
        "ecosystem_repos": [
            ("https://github.com/swiftlang/swift-foundation.git", ["Sources"]),
            ("https://github.com/apple/swift-collections.git", ["Sources", "Documentation"]),
            ("https://github.com/pointfreeco/swift-composable-architecture.git", ["Sources", "Examples"]),
            ("https://github.com/vapor/vapor.git", ["Sources"]),
        ],
        "hf_sources": [
            {"repo": "bigcode/the-stack-v2-dedup", "data_dir": "data/Swift", "text_col": "content"},
        ],
    },
    "web": {
        "quota_tokens_b": 2.4,
        "docs_repos": [
            ("https://github.com/mdn/content.git", ["files/en-us/web/html", "files/en-us/web/css", "files/en-us/web/api", "files/en-us/web/javascript"]),
            ("https://github.com/whatwg/html.git", ["source"]),
            ("https://github.com/w3c/csswg-drafts.git", ["css-grid-2", "css-grid-3", "css-nesting-1", "css-contain-3", "css-anchor-position-1", "css-view-transitions-1", "selectors-4"]),
        ],
        "ecosystem_repos": [
            ("https://github.com/tailwindlabs/tailwindcss.git", ["packages/tailwindcss/src"]),
            ("https://github.com/radix-ui/primitives.git", ["packages/react"]),
            ("https://github.com/argyleink/open-props.git", ["src"]),
        ],
        "hf_sources": [
            {"repo": "HuggingFaceTB/stack-edu", "config": "HTML", "text_col": "text"},
            {"repo": "bigcode/the-stack-v2-dedup", "data_dir": "data/CSS", "text_col": "content"},
        ],
    },
    "python": {
        "quota_tokens_b": 1.0,
        "docs_repos": [
            ("https://github.com/python/cpython.git", ["Doc/tutorial", "Doc/reference", "Doc/library", "Doc/whatsnew"]),
            ("https://github.com/fastapi/fastapi.git", ["docs/en/docs"]),
            ("https://github.com/pydantic/pydantic.git", ["docs"]),
        ],
        "ecosystem_repos": [],
        "hf_sources": [],
    },
    "cpp_llvm": {
        "quota_tokens_b": 1.0,
        "docs_repos": [
            ("https://github.com/isocpp/CppCoreGuidelines.git", ["."]),
            ("https://github.com/NVIDIA/cccl.git", ["docs", "examples"]),
        ],
        "ecosystem_repos": [],
        "hf_sources": [],
    },
    "go": {
        "quota_tokens_b": 0.6,
        "docs_repos": [
            ("https://github.com/golang/website.git", ["_content/doc", "_content/ref"]),
        ],
        "ecosystem_repos": [],
        "hf_sources": [],
    },
    "java": {
        "quota_tokens_b": 0.6,
        "docs_repos": [
            ("https://github.com/spring-projects/spring-boot.git", ["documentation/spring-boot-docs/src/docs/antora", "documentation/spring-boot-actuator-docs/src/docs/antora"]),
            ("https://github.com/openjdk/jdk.git", ["doc", "src/java.base/share/classes/java/util/concurrent", "src/java.base/share/classes/java/lang/foreign"]),
        ],
        "ecosystem_repos": [],
        "hf_sources": [],
    },
    "ts_js": {
        "quota_tokens_b": 0.4,
        "docs_repos": [
            ("https://github.com/microsoft/TypeScript-Website.git", ["packages/documentation/copy/en"]),
            ("https://github.com/reactjs/react.dev.git", ["src/content"]),
        ],
        "ecosystem_repos": [],
        "hf_sources": [],
    },
    "sql_lean": {
        "quota_tokens_b": 0.4,
        "docs_repos": [
            ("https://github.com/leanprover/lean4.git", ["doc"]),
            ("https://github.com/leanprover-community/mathlib4.git", ["Mathlib/Algebra", "Mathlib/Analysis", "Mathlib/NumberTheory"]),
        ],
        "ecosystem_repos": [],
        "hf_sources": [],
    },
}


def is_clean_code_text(text: str, min_chars: int = 120, max_chars: int = 200_000) -> bool:
    if not text or len(text) < min_chars or len(text) > max_chars:
        return False
    if "\x00" in text or "\ufffd" in text:
        return False
    lines = text.splitlines()
    if not lines:
        return False
    # Reject minified/generated blobs
    avg_len = len(text) / max(1, len(lines))
    if avg_len > 220:
        return False
    max_len = max(len(l) for l in lines[:200])
    if max_len > 2500:
        return False
    return True


def sparse_clone_and_extract(
    repo_url: str,
    subdirs: list[str],
    out_fh,
    seen_hashes: set[str],
    budget_bytes: int,
    stack_name: str,
    tier_label: str,
    tmp_root: Path,
) -> tuple[int, int]:
    """Shallow sparse-clone a GitHub repo, emit clean documents, and immediately delete temp clone."""
    repo_slug = repo_url.rstrip("/").split("/")[-1].removesuffix(".git")
    clone_dir = tmp_root / f"{stack_name}_{repo_slug}_{int(time.time()*1000)%100000}"
    written = 0
    docs = 0
    try:
        use_sparse = subdirs != ["."]
        cmd = ["git", "clone", "--depth", "1", "--filter=blob:none"]
        if use_sparse:
            cmd.append("--sparse")
        cmd.extend([repo_url, str(clone_dir)])
        rc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if rc.returncode != 0:
            print(f"  [WARN] git clone failed for {repo_url}: {rc.stderr.strip()[:160]}", flush=True)
            return 0, 0
        if use_sparse:
            sp = subprocess.run(
                ["git", "-c", "safe.directory=*", "-C", str(clone_dir), "sparse-checkout", "set", *subdirs],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            if sp.returncode != 0:
                print(f"  [WARN] sparse-checkout fallback for {repo_url}: {sp.stderr.strip()[:120]}", flush=True)

        for root_dir, dirnames, filenames in os.walk(clone_dir):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES]
            for fn in sorted(filenames):
                if written >= budget_bytes:
                    break
                if fn in SKIP_EXACT_NAMES or fn.endswith(SKIP_FILE_SUFFIXES):
                    continue
                p = Path(root_dir) / fn
                if p.suffix.lower() not in CODE_EXTS:
                    continue
                try:
                    raw = p.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                raw = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
                if not is_clean_code_text(raw):
                    continue
                h = hashlib.sha256(raw[:4096].encode("utf-8")).hexdigest()[:16]
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                rel = p.relative_to(clone_dir).as_posix()
                rec = f"# [{stack_name}/{tier_label}] {repo_slug}/{rel}\n{raw}{DOC_SEP}"
                nb = len(rec.encode("utf-8"))
                out_fh.write(rec)
                written += nb
                docs += 1
            if written >= budget_bytes:
                break
    finally:
        if clone_dir.exists():
            shutil.rmtree(clone_dir, ignore_errors=True)
    return written, docs


def stream_hf_code(
    hf_cfg: dict,
    out_fh,
    seen_hashes: set[str],
    budget_bytes: int,
    stack_name: str,
) -> tuple[int, int]:
    """Stream high-volume permissive code from HuggingFace datasets without filling disk."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("  [SKIP] HuggingFace `datasets` not installed; install `datasets` for Tier 1 HF streaming.", flush=True)
        return 0, 0

    repo = hf_cfg["repo"]
    kwargs = {"split": "train", "streaming": True}
    if hf_cfg.get("config"):
        kwargs["name"] = hf_cfg["config"]
    if hf_cfg.get("data_dir"):
        kwargs["data_dir"] = hf_cfg["data_dir"]

    written = 0
    docs = 0
    text_col = hf_cfg.get("text_col", "content")
    try:
        ds = load_dataset(repo, **kwargs)
        for row in ds:
            if written >= budget_bytes:
                break
            path_str = str(row.get("path") or row.get("max_stars_repo_path") or "")
            if path_str.endswith(SKIP_FILE_SUFFIXES) or os.path.basename(path_str) in SKIP_EXACT_NAMES:
                continue
            txt = row.get(text_col) or row.get("text") or row.get("content") or ""
            if not isinstance(txt, str):
                continue
            txt = txt.replace("\r\n", "\n").replace("\r", "\n").strip()
            if not is_clean_code_text(txt):
                continue
            if stack_name == "flutter" and ("package:flutter/" not in txt and "import 'dart:" not in txt):
                continue
            h = hashlib.sha256(txt[:4096].encode("utf-8")).hexdigest()[:16]
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            header = f"# [{stack_name}/hf:{repo}] {path_str}\n" if path_str else ""
            rec = f"{header}{txt}{DOC_SEP}"
            out_fh.write(rec)
            written += len(rec.encode("utf-8"))
            docs += 1
    except Exception as e:
        print(f"  [WARN] HF stream {repo}: {e}", flush=True)
    return written, docs


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch all-latest 2025-2026 code corpora (3-tier, zero distillation).")
    ap.add_argument("--out_dir", type=Path, required=True, help="Output root directory for .txt shards")
    ap.add_argument("--tier", choices=["docs", "ecosystem", "hf", "all"], default="docs")
    ap.add_argument("--stacks", default="all", help="Comma-separated stacks or 'all'")
    ap.add_argument("--max_mb_per_stack", type=int, default=250, help="MB budget per stack per tier")
    ap.add_argument("--dry_run", action="store_true", help="Print plan without downloading")
    args = ap.parse_args()

    selected = list(STACKS.keys()) if args.stacks == "all" else [s.strip() for s in args.stacks.split(",") if s.strip()]
    for s in selected:
        if s not in STACKS:
            print(f"[ERR] Unknown stack '{s}'. Valid: {', '.join(STACKS.keys())}", file=sys.stderr)
            return 1

    if args.dry_run:
        print(f"=== DRY RUN: tier={args.tier} | out_dir={args.out_dir} | budget={args.max_mb_per_stack} MB/stack ===")
        for s in selected:
            cfg = STACKS[s]
            print(f"  - {s:10s} (quota {cfg['quota_tokens_b']:.1f}B tok): "
                  f"docs={len(cfg['docs_repos'])} repos, eco={len(cfg['ecosystem_repos'])} repos, hf={len(cfg['hf_sources'])} sources")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="code_latest_2026_"))
    budget = args.max_mb_per_stack * MB
    try:
        for s in selected:
            cfg = STACKS[s]
            seen: set[str] = set()
            print(f"\n=== Stack: {s} (tier={args.tier}) ===", flush=True)
            if args.tier in ("docs", "all") and cfg["docs_repos"]:
                out_p = args.out_dir / "anneal_docs_2026" / f"{s}_docs_latest.txt"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                tot_b, tot_d = 0, 0
                with out_p.open("w", encoding="utf-8", buffering=2 * MB) as fh:
                    for url, subdirs in cfg["docs_repos"]:
                        if tot_b >= budget:
                            break
                        b, d = sparse_clone_and_extract(url, subdirs, fh, seen, budget - tot_b, s, "docs_2026", tmp_root)
                        tot_b += b
                        tot_d += d
                print(f"  [docs] -> {out_p.name}: {tot_b/MB:.2f} MiB ({tot_d:,} docs)", flush=True)

            if args.tier in ("ecosystem", "all") and cfg["ecosystem_repos"]:
                out_p = args.out_dir / "ecosystem_2026" / f"{s}_ecosystem_latest.txt"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                tot_b, tot_d = 0, 0
                with out_p.open("w", encoding="utf-8", buffering=2 * MB) as fh:
                    for url, subdirs in cfg["ecosystem_repos"]:
                        if tot_b >= budget:
                            break
                        b, d = sparse_clone_and_extract(url, subdirs, fh, seen, budget - tot_b, s, "eco_2026", tmp_root)
                        tot_b += b
                        tot_d += d
                print(f"  [eco]  -> {out_p.name}: {tot_b/MB:.2f} MiB ({tot_d:,} docs)", flush=True)

            if args.tier in ("hf", "all") and cfg["hf_sources"]:
                out_p = args.out_dir / "hf_volume" / f"{s}_hf_volume.txt"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                tot_b, tot_d = 0, 0
                with out_p.open("w", encoding="utf-8", buffering=2 * MB) as fh:
                    for hf_cfg in cfg["hf_sources"]:
                        if tot_b >= budget:
                            break
                        b, d = stream_hf_code(hf_cfg, fh, seen, budget - tot_b, s)
                        tot_b += b
                        tot_d += d
                print(f"  [hf]   -> {out_p.name}: {tot_b/MB:.2f} MiB ({tot_d:,} docs)", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
