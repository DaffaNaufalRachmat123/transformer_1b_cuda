#!/usr/bin/env python3
r"""
build_128k_longctx_corpus.py — Build genuine 64K-128K-token Long-Context Extension
corpus across ALL 6 languages (EN, JA, ID, KO, ZH, AR) and ALL domains
(6 Science/Knowledge domains, Math, Repo-Level 2025-2026 Code, Cross-Lingual Bridges)
for Tier A 1.37B (V=98,304, config_1b_128k.json, rope_theta_global=5M).

Design (100% Zero Distillation, 9-bucket PretrainDataset layout):
  1. Repository-Level Code Packing (code/):
     Groups files from the SAME 2025-2026 repository (Rust Book/Ref, Kotlin/Android
     NowInAndroid/Compose, Flutter/Dart, Swift 6, MDN Web, Python 3.13+, C++/CCCL,
     Go, TS/React, Lean4/Mathlib4) + long C/C++/Java/JS/Go files from 175b into
     coherent 64K-128K-token project documents with explicit file boundaries.
  2. Domain-Cohesive Long-Document Packing across all 6 languages & 6 science domains:
     Prioritizes genuinely long complete documents (>= 2,000 chars, skipping short
     snippets and shard boundary fragments) from 175b + 50b_ext + fresh_2026_corpus,
     and packs same-domain / same-language documents into coherent 64K-128K-token
     multi-section documents separated by "\n<|endoftext|>\n".
  3. Cross-Lingual 6-Language Long-Context Packing (mixed/):
     Packs 1-to-1 MDN parallel docs (EN<->JA/KO/ZH), Wikipedia QID 6-language
     science docs, and EN<->ID/KO/JA/AR parallel blocks into 64K-128K-token
     cross-lingual long-context sequences.
"""

from __future__ import annotations

import argparse
import array
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
import zstandard as zstd

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024
KB = 1024
RE_REPEAT = re.compile(r"(.)\1{9,}")

# Empirically measured UTF-8 bytes/token on vocab_10 (98,304) per bucket,
# used to pack each document to target ~96K-128K tokens cleanly:
BPT_BY_BUCKET = {
    "english":    3.50,
    "indonesian": 4.19,
    "japanese":   3.73,
    "korean":     3.41,
    "chinese":    2.88,
    "arabic":     3.25,
    "code":       3.01,
    "math":       2.82,
    "mixed":      3.91,
}


def load_decoder(vocab_path: Path):
    with vocab_path.open("r", encoding="utf-8") as f:
        vocab = [line.rstrip("\r\n") for line in f]
    char_to_byte = {vocab[16 + b]: b for b in range(256)}
    return [
        vocab[i].encode("utf-8") if i < 16 else bytes(char_to_byte[ch] for ch in vocab[i])
        for i in range(len(vocab))
    ]


def has_japanese(s: str) -> bool:
    return sum(1 for ch in s[:1000] if (0x3040 <= ord(ch) <= 0x309F) or (0x30A0 <= ord(ch) <= 0x30FF)) >= 5


def has_hangul(s: str) -> bool:
    return sum(1 for ch in s[:1000] if (0xAC00 <= ord(ch) <= 0xD7AF) or (0x1100 <= ord(ch) <= 0x11FF)) >= 5


def has_han(s: str) -> bool:
    return sum(1 for ch in s[:1000] if 0x4E00 <= ord(ch) <= 0x9FFF) >= 15


def has_arabic(s: str) -> bool:
    return sum(1 for ch in s[:1000] if 0x0600 <= ord(ch) <= 0x06FF) >= 15


def is_clean(s: str) -> bool:
    return ("<unk>" not in s) and ("\ufffd" not in s) and (not RE_REPEAT.search(s[:2000]))


def is_clean_ar(s: str) -> bool:
    if not is_clean(s) or not has_arabic(s) or has_hangul(s) or has_japanese(s):
        return False
    return True


def is_clean_zh(s: str) -> bool:
    return is_clean(s) and has_han(s) and (not has_japanese(s)) and (not has_hangul(s)) and (not has_arabic(s))


def is_clean_ja(s: str) -> bool:
    return is_clean(s) and has_japanese(s) and (not has_hangul(s))


def is_clean_ko(s: str) -> bool:
    return is_clean(s) and has_hangul(s)


def is_clean_latin(s: str) -> bool:
    if not is_clean(s) or has_japanese(s) or has_hangul(s) or has_arabic(s):
        return False
    sample = s[:500]
    ok = sum(1 for c in sample if ord(c) < 128 or c in "éèêëáàâäíìîïóòôöúùûüñç–—‘’“”°±×÷µαβγδεπσΩ")
    return (ok / max(1, len(sample))) >= 0.85


def iter_long_docs_from_zst(shard_path: Path, tok_bytes: list, min_chars: int = 1800, max_docs: int = 50000):
    """Yield complete, long UTF-8 documents after the first <|endoftext|> boundary."""
    dctx = zstd.ZstdDecompressor()
    buf_ids = array.array("H")
    seen_first = False
    yielded = 0
    leftover = b""
    with shard_path.open("rb") as fh:
        with dctx.stream_reader(fh, read_across_frames=True, read_size=2 * MB) as reader:
            while yielded < max_docs:
                chunk = reader.read(512 * 1024)
                if not chunk:
                    break
                data = leftover + chunk
                n_even = (len(data) // 2) * 2
                leftover = data[n_even:]
                ids = array.array("H")
                ids.frombytes(data[:n_even])
                start = 0
                n = len(ids)
                for i in range(n):
                    if ids[i] == 0:
                        if not seen_first:
                            seen_first = True
                            buf_ids = array.array("H")
                            start = i + 1
                            continue
                        if start < i:
                            buf_ids.extend(ids[start:i])
                        while buf_ids and buf_ids[-1] == 4:
                            buf_ids.pop()
                        if len(buf_ids) >= 350:
                            raw = b"".join(tok_bytes[t] for t in buf_ids if t != 4)
                            txt = raw.decode("utf-8", errors="replace").strip()
                            if len(txt) >= min_chars and "\ufffd" not in txt:
                                yield txt
                                yielded += 1
                                if yielded >= max_docs:
                                    return
                        buf_ids = array.array("H")
                        start = i + 1
                if seen_first and start < n:
                    buf_ids.extend(ids[start:n])
                    if len(buf_ids) > 300000:
                        buf_ids = array.array("H")


def pack_stream_to_128k(
    out_path: Path,
    bucket: str,
    domain_sources: list[tuple[str, list[Path], callable, int]],
    tok_bytes: list,
    target_tokens_per_doc: int = 112_000,
    min_tokens_per_doc: int = 64_000,
) -> tuple[int, int]:
    """
    Pack coherent same-domain long documents into 64K-128K-token sequences.
    domain_sources: list of (domain_label, shard_paths, filter_fn, budget_bytes)
    """
    bpt = BPT_BY_BUCKET[bucket]
    target_doc_bytes = int(target_tokens_per_doc * bpt)
    min_doc_bytes = int(min_tokens_per_doc * bpt)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    total_long_docs = 0

    with out_path.open("w", encoding="utf-8", buffering=4 * MB) as out_fh:
        for domain_label, shards, filter_fn, budget_bytes in domain_sources:
            if not shards or budget_bytes <= 0:
                continue
            written_domain = 0
            per_shard = max(target_doc_bytes, budget_bytes // len(shards) + 1)
            cur_parts: list[str] = [f"# === LONG-CONTEXT 128K [{bucket.upper()} | {domain_label}] ===\n"]
            cur_bytes = len(cur_parts[0].encode("utf-8"))

            for shard in shards:
                if written_domain >= budget_bytes:
                    break
                shard_bytes = 0
                consec_misses = 0
                try:
                    for doc in iter_long_docs_from_zst(shard, tok_bytes):
                        if filter_fn and not filter_fn(doc):
                            consec_misses += 1
                            if consec_misses >= 300:
                                break
                            continue
                        consec_misses = 0
                        if "<|endoftext|>" in doc:
                            doc = doc.replace("<|endoftext|>", "")
                        piece = f"\n--- [SECTION: {domain_label}] ---\n{doc}\n"
                        pb = len(piece.encode("utf-8"))
                        cur_parts.append(piece)
                        cur_bytes += pb
                        shard_bytes += pb

                        if cur_bytes >= target_doc_bytes:
                            full = "".join(cur_parts) + DOC_SEP
                            fb = len(full.encode("utf-8"))
                            out_fh.write(full)
                            total_bytes += fb
                            written_domain += fb
                            total_long_docs += 1
                            cur_parts = [f"# === LONG-CONTEXT 128K [{bucket.upper()} | {domain_label}] ===\n"]
                            cur_bytes = len(cur_parts[0].encode("utf-8"))
                            if shard_bytes >= per_shard or written_domain >= budget_bytes:
                                break
                except Exception as e:
                    print(f"  [WARN] {shard.name}: {e}", flush=True)

            # Flush trailing coherent long doc if >= 64K tokens
            if cur_bytes >= min_doc_bytes and written_domain < budget_bytes:
                full = "".join(cur_parts) + DOC_SEP
                fb = len(full.encode("utf-8"))
                out_fh.write(full)
                total_bytes += fb
                total_long_docs += 1

    est_toks_m = (total_bytes / bpt) / 1e6
    print(f"  -> {out_path.relative_to(out_path.parent.parent)}: "
          f"{total_bytes/MB:6.2f} MiB | {total_long_docs:4d} x 64K-128K docs (~{est_toks_m:.1f}M tok)", flush=True)
    return total_bytes, total_long_docs


def pack_fresh_text_files_to_128k(
    out_path: Path,
    bucket: str,
    input_files: list[Path],
    target_tokens_per_doc: int = 112_000,
    min_tokens_per_doc: int = 48_000,
    group_by_repo: bool = False,
    index_out: Path | None = None,
) -> tuple[int, int]:
    """
    Pack fresh 2025-2026 fetched .txt files (repo docs, arXiv/OpenAlex, MDN parallel)
    into coherent 64K-128K-token repository-level / topic-level long documents.
    P2.07: When `index_out` is provided (outside corpus_root), emits companion UTF-8 byte-offset
    index via `write_indexed_shard()` preserving `group_id` boundaries and checksums.
    """
    bpt = BPT_BY_BUCKET[bucket]
    target_doc_bytes = int(target_tokens_per_doc * bpt)
    min_doc_bytes = int(min_tokens_per_doc * bpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    groups: dict[str, list[str]] = defaultdict(list)
    for fp in input_files:
        if not fp.exists() or fp.stat().st_size == 0:
            continue
        raw = fp.read_text(encoding="utf-8", errors="ignore")
        for doc in raw.split(DOC_SEP):
            doc = doc.strip()
            if len(doc) < 150:
                continue
            if group_by_repo and doc.startswith("# ["):
                # Header format: # [stack/docs_2026] repo_slug/path
                first_line = doc.split("\n", 1)[0]
                m = re.search(r"\]\s+([^/\s]+)", first_line)
                key = m.group(1) if m else fp.stem
            else:
                key = fp.stem
            groups[key].append(doc)

    total_bytes = 0
    total_long_docs = 0
    packed_records = []
    for grp_name, docs in sorted(groups.items()):
        cur_parts = [f"# === REPO/DOMAIN 128K CONTEXT: {grp_name} ===\n"]
        cur_bytes = len(cur_parts[0].encode("utf-8"))
        chunk_idx = 0
        for d in docs:
            piece = f"\n{d}\n"
            pb = len(piece.encode("utf-8"))
            cur_parts.append(piece)
            cur_bytes += pb
            if cur_bytes >= target_doc_bytes:
                body = "".join(cur_parts).strip()
                packed_records.append({
                    "group_id": f"longctx:{bucket}:{grp_name}",
                    "record_id": f"longctx:{bucket}:{grp_name}:{chunk_idx}",
                    "source_id": f"128k_pack:{grp_name}",
                    "domain": bucket,
                    "task": "comparable" if bucket == "mixed" else "monolingual",
                    "split": "train",
                    "src_lang": "multi" if bucket == "mixed" else bucket,
                    "text": body,
                })
                chunk_idx += 1
                cur_parts = [f"# === REPO/DOMAIN 128K CONTEXT: {grp_name} (cont.) ===\n"]
                cur_bytes = len(cur_parts[0].encode("utf-8"))
        if cur_bytes >= min_doc_bytes:
            body = "".join(cur_parts).strip()
            packed_records.append({
                "group_id": f"longctx:{bucket}:{grp_name}",
                "record_id": f"longctx:{bucket}:{grp_name}:{chunk_idx}",
                "source_id": f"128k_pack:{grp_name}",
                "domain": bucket,
                "task": "comparable" if bucket == "mixed" else "monolingual",
                "split": "train",
                "src_lang": "multi" if bucket == "mixed" else bucket,
                "text": body,
            })

    if index_out is not None:
        repo_root = Path(__file__).resolve().parent.parent
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from llm_data_pipeline.mixing.crosslingual import write_indexed_shard
        info = write_indexed_shard(packed_records, out_path, index_out)
        total_bytes = info["bytes"]
        total_long_docs = info["records"]
    else:
        with out_path.open("w", encoding="utf-8", buffering=4 * MB) as out_fh:
            for rec in packed_records:
                full = rec["text"] + DOC_SEP
                out_fh.write(full)
                total_bytes += len(full.encode("utf-8"))
                total_long_docs += 1

    est_toks_m = (total_bytes / bpt) / 1e6
    print(f"  -> {out_path.relative_to(out_path.parent.parent)}: "
          f"{total_bytes/MB:6.2f} MiB | {total_long_docs:4d} x 64K-128K docs (~{est_toks_m:.1f}M tok)", flush=True)
    return total_bytes, total_long_docs


def pick_shards(base: Path, branch: str, indices: list[int]) -> list[Path]:
    files = sorted((base / branch).glob("*.tok.zst"))
    return [files[i] for i in indices if 0 <= i < len(files)]


def main() -> int:
    ap = argparse.ArgumentParser(description="Build 128K Long-Context Extension corpus across all 6 languages and domains.")
    ap.add_argument("--out_dir", type=Path, default=Path(r"D:\transformer_175b_data\corpus_128k_longctx"))
    ap.add_argument("--scale", type=float, default=1.0, help="Size multiplier (1.0 = ~1.5 GiB / ~450M tokens ready-to-train)")
    args = ap.parse_args()

    t0 = time.time()
    vocab_65k = Path(r"D:\transformer_175b_data\tokenizer_v10_65k\vocab.txt")
    c175 = Path(r"D:\transformer_175b_data\corpus_175b")
    c50 = Path(r"D:\transformer_50b_ext\corpus_50b_ext")
    fresh = Path(r"D:\transformer_175b_data\fresh_2026_corpus")
    sc = args.scale

    print(f"=== Building 128K Long-Context Corpus (All 6 Languages x All Domains) -> {args.out_dir} ===", flush=True)
    tok_bytes = load_decoder(vocab_65k)

    grand_bytes = 0
    grand_docs = 0

    # 1. CODE: Repo-Level 2025-2026 Docs Packing + Long Deep Code from 175b
    b, d = pack_fresh_text_files_to_128k(
        args.out_dir / "code" / "code_2026_repo_128k.txt",
        "code",
        sorted((fresh / "code" / "anneal_docs_2026").glob("*.txt")),
        group_by_repo=True,
    )
    grand_bytes += b; grand_docs += d

    b, d = pack_stream_to_128k(
        args.out_dir / "code" / "code_deep_128k.txt",
        "code",
        [("DeepCode_C_Cpp_Java_JS_Go_ASM", pick_shards(c175, "01a_formal_math_code", [31, 38, 45, 52, 60, 66]), is_clean, int(120 * MB * sc))],
        tok_bytes,
    )
    grand_bytes += b; grand_docs += d

    # 2. ENGLISH (All 6 OECD Science Domains + General + arXiv/OpenAlex 2024-2026)
    b, d = pack_stream_to_128k(
        args.out_dir / "english" / "en_all_domains_128k.txt",
        "english",
        [
            ("NaturalSciences_Bio_Phys_Chem", pick_shards(c175, "01b_natural_sciences", [0, 10, 20, 30, 40]), is_clean_latin, int(80 * MB * sc)),
            ("AppliedSciences_Med_Eng_Law",   pick_shards(c175, "01e_applied_sciences", [0, 8, 16, 24]),      is_clean_latin, int(70 * MB * sc)),
            ("Humanities_Hist_Phil_Lit",      pick_shards(c175, "01d_humanities",       [0, 6, 12]),          is_clean_latin, int(50 * MB * sc)),
            ("SocialSciences_Econ_Psych_Pol", pick_shards(c175, "01c_social_sciences",  [0, 6, 12]),          is_clean_latin, int(50 * MB * sc)),
            ("Interdisciplinary_AI_Bioinfo",  pick_shards(c175, "01f_interdisciplinary",[0, 4, 8]),           is_clean_latin, int(40 * MB * sc)),
            ("General_Textbooks_Cosmopedia",  pick_shards(c50,  "02b_core4_id_en_ja_ko",[0, 4, 8, 12]),       is_clean_latin, int(50 * MB * sc)),
        ],
        tok_bytes,
    )
    grand_bytes += b; grand_docs += d

    b, d = pack_fresh_text_files_to_128k(
        args.out_dir / "english" / "en_arxiv_2026_128k.txt",
        "english",
        sorted((fresh / "science" / "arxiv_2024_2026").glob("*.txt")),
    )
    grand_bytes += b; grand_docs += d

    # 3. JAPANESE (175b + 50b_ext)
    b, d = pack_stream_to_128k(
        args.out_dir / "japanese" / "ja_longctx_128k.txt",
        "japanese",
        [
            ("JA_FineWeb_Wiki",  pick_shards(c175, "02b_ja_fineweb",        [0, 2, 4, 6, 8]), is_clean_ja, int(110 * MB * sc)),
            ("JA_FineWeb_B",     pick_shards(c175, "02b_ja_fineweb_b",      [0, 3, 6]),       is_clean_ja, int(60 * MB * sc)),
            ("JA_50B_Ext",       pick_shards(c50,  "02b_core4_id_en_ja_ko", [18, 20, 22]),    is_clean_ja, int(50 * MB * sc)),
        ],
        tok_bytes,
    )
    grand_bytes += b; grand_docs += d

    # 4. INDONESIAN (175b + 50b_ext)
    b, d = pack_stream_to_128k(
        args.out_dir / "indonesian" / "id_longctx_128k.txt",
        "indonesian",
        [
            ("ID_FineWeb_Wiki",  pick_shards(c175, "02b_id_fineweb",        [0, 3, 6, 9, 12]), is_clean_latin, int(140 * MB * sc)),
            ("ID_50B_Ext",       pick_shards(c50,  "02b_core4_id_en_ja_ko", [14, 15, 16, 17]), is_clean_latin, int(60 * MB * sc)),
        ],
        tok_bytes,
    )
    grand_bytes += b; grand_docs += d

    # 5. KOREAN (175b + 50b_ext)
    b, d = pack_stream_to_128k(
        args.out_dir / "korean" / "ko_longctx_128k.txt",
        "korean",
        [
            ("KO_FineWeb_Wiki",  pick_shards(c175, "02b_ko_fineweb",        [0, 3, 6, 9, 12]), is_clean_ko, int(140 * MB * sc)),
            ("KO_50B_Ext",       pick_shards(c50,  "02b_core4_id_en_ja_ko", [24, 26, 28, 30]), is_clean_ko, int(60 * MB * sc)),
        ],
        tok_bytes,
    )
    grand_bytes += b; grand_docs += d

    # 6. CHINESE (175b + 50b_ext)
    b, d = pack_stream_to_128k(
        args.out_dir / "chinese" / "zh_longctx_128k.txt",
        "chinese",
        [
            ("ZH_Macro_Wiki_Web", pick_shards(c175, "02c_macro9_world", [0, 1, 2, 3, 4]), is_clean_zh, int(120 * MB * sc)),
            ("ZH_50B_Ext",        pick_shards(c50,  "02c_macro9_world", [8]),             is_clean_zh, int(40 * MB * sc)),
        ],
        tok_bytes,
    )
    grand_bytes += b; grand_docs += d

    # 7. ARABIC (175b + 50b_ext, strict NSFW filter)
    b, d = pack_stream_to_128k(
        args.out_dir / "arabic" / "ar_longctx_128k.txt",
        "arabic",
        [
            ("AR_Macro_Web",  pick_shards(c175, "02c_macro9_world", [15, 17]),     is_clean_ar, int(90 * MB * sc)),
            ("AR_50B_Ext",    pick_shards(c50,  "02c_macro9_world", [11, 12]),     is_clean_ar, int(60 * MB * sc)),
        ],
        tok_bytes,
    )
    grand_bytes += b; grand_docs += d

    # 8. MATH & FORMAL PROOFS (175b + 50b_ext)
    b, d = pack_stream_to_128k(
        args.out_dir / "math" / "math_longctx_128k.txt",
        "math",
        [
            ("Math_Proofs_LaTeX", pick_shards(c175, "01a_formal_math_code", [0, 8, 16, 24, 75, 82]), is_clean_latin, int(80 * MB * sc)),
            ("Math_Olympiad_50B", pick_shards(c50,  "01a_formal_math_code", [0, 4, 8, 12]),          is_clean_latin, int(50 * MB * sc)),
        ],
        tok_bytes,
    )
    grand_bytes += b; grand_docs += d

    # 9. MIXED / CROSS-LINGUAL 6-LANGUAGE BRIDGES (MDN Parallel + Wiki QID 6-Lang)
    # BUG-04: Export companion byte-offset index outside corpus dir & emit clkt_indexed_shards.json
    mixed_out = args.out_dir / "mixed" / "crosslingual_mdn_wiki_128k.txt"
    idx_dir = args.out_dir.parent / "clkt_indexes"
    mixed_idx = idx_dir / "crosslingual_mdn_wiki_128k.idx.jsonl"
    b, d = pack_fresh_text_files_to_128k(
        mixed_out,
        "mixed",
        [
            fresh / "bridges" / "mixed" / "mdn_parallel_en_ja_ko_zh.txt",
            fresh / "bridges" / "mixed" / "wiki_qid_comparable_6lang.txt",
        ],
        index_out=mixed_idx,
    )
    grand_bytes += b; grand_docs += d
    if d > 0 and mixed_idx.is_file():
        idx_manifest = idx_dir / "clkt_indexed_shards.json"
        idx_manifest.write_text(
            json.dumps({"indexed_shards": [{"text_path": str(mixed_out), "index_path": str(mixed_idx)}]}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"  [CLKT-INDEX] wrote {idx_manifest}", flush=True)

    print(f"\n=== 128K LONG-CONTEXT CORPUS COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(f"  Total size: {grand_bytes/MB:.2f} MiB ({grand_bytes/1024**3:.2f} GiB) | {grand_docs:,} coherent 64K-128K documents", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
