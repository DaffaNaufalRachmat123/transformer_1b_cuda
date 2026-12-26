#!/usr/bin/env python3
r"""
clean_dedup_corpus_180b.py — 7-Stage Structural Cleaner, 2-Level Deduplicator
(Exact SHA-256 + MinHash LSH 0.80), Parallel Tag Repair, & Holdout Decontaminator
for Tier A 1.37B (6 Languages EN/JA/ID/KO/ZH/AR · V=98,304 · 180B Budget).

Policy:
  - ZERO NSFW / adult content filtering (strictly structural cleanliness only).
  - ZERO distillation / synthetic rewriting.
  - Option B (--mode pilot): cleans a stratified multi-branch pilot sample into
    D:\transformer_175b_data\corpus_clean_pilot_98k\ WITHOUT modifying or deleting
    a single byte of 175b or 50b_ext.
  - Option A (--mode full): streams all shards per branch (never deletes originals
    unless --delete-source-after-verify is explicitly passed).
"""

from __future__ import annotations

import argparse
import array
import collections
import hashlib
import json
import re
import sys
import time
import unicodedata
import zlib
from pathlib import Path
import zstandard as zstd

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024
KB = 1024

# Structural hygiene patterns (NO NSFW keywords!)
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RE_CORRUPT_LETTER_RUN = re.compile(r"([^\W\d_])\1{9,}", re.U)  # e.g. ąąąąąąąąąą (letters only, NOT === or ---)
RE_ASCII_DIVIDER = re.compile(r"([=\-*_#~`\.])\1{16,}")        # collapse legitimate long dividers to 16 chars
RE_HTML_SOUP = re.compile(r"<(?:div|span|script|style|table|tr|td|a\s+href|img\s+src|meta|link|iframe)\b", re.I)
RE_WS = re.compile(r"\s+")
RE_LICENSE_HDR = re.compile(
    r"(?is)^(?:/\*[\s\S]{300,3000}?(?:apache license|mit license|gnu general public license|permission is hereby granted|redistribution and use in source)[\s\S]*?\*/"
    r"|(?:(?://|#|--)\s*[^\n]*\n){12,})"
)

# 128-permutation MinHash constants (universal hashing mod Mersenne prime 2^61 - 1)
MERSENNE_PRIME = (1 << 61) - 1
NUM_PERM = 128
NUM_BANDS = 16
ROWS_PER_BAND = 8  # 16 * 8 = 128 -> LSH threshold ~(1/16)^(1/8) ~= 0.71, verified >= 0.80 exact Jaccard
_MINHASH_A = [(0x9E3779B97F4A7C15 * (i + 1) + 0xBF58476D1CE4E5B9) % MERSENNE_PRIME or 1 for i in range(NUM_PERM)]
_MINHASH_B = [(0x94D049BB133111EB * (i + 7) + 0x100000001B3) % MERSENNE_PRIME for i in range(NUM_PERM)]


class FastMinHashLSH:
    """Zero-dependency 128-perm MinHash LSH (16 bands x 8 rows) with exact signature verification."""

    def __init__(self, jaccard_threshold: float = 0.80):
        self.threshold = jaccard_threshold
        self.buckets: list[dict[int, list[int]]] = [collections.defaultdict(list) for _ in range(NUM_BANDS)]
        self.sigs: list[tuple[int, ...]] = []

    @staticmethod
    def compute_signature(text: str) -> tuple[int, ...]:
        norm = RE_WS.sub(" ", text.lower().strip())
        # Use 5-word shingles for spaced scripts, fallback to 8-char shingles for CJK/no-space text
        words = norm.split()
        if len(words) >= 20:
            shingles = {
                zlib.crc32(" ".join(words[i : i + 5]).encode("utf-8", errors="ignore")) & 0xFFFFFFFF
                for i in range(min(len(words) - 4, 400))
            }
        else:
            step = max(1, len(norm) // 400)
            shingles = {
                zlib.crc32(norm[i : i + 8].encode("utf-8", errors="ignore")) & 0xFFFFFFFF
                for i in range(0, max(1, len(norm) - 7), step)
            }
        if not shingles:
            return (0,) * NUM_PERM
        sig = []
        p = MERSENNE_PRIME
        for a, b in zip(_MINHASH_A, _MINHASH_B):
            m = p
            for sh in shingles:
                hv = (a * sh + b) % p
                if hv < m:
                    m = hv
            sig.append(m)
        return tuple(sig)

    def check_and_insert(self, text: str) -> bool:
        """Returns True if text is a near-duplicate (Jaccard >= threshold) of an already-indexed doc."""
        sig = self.compute_signature(text)
        candidates: set[int] = set()
        band_keys = []
        for b_idx in range(NUM_BANDS):
            start = b_idx * ROWS_PER_BAND
            bk = hash(sig[start : start + ROWS_PER_BAND])
            band_keys.append(bk)
            hits = self.buckets[b_idx].get(bk)
            if hits:
                candidates.update(hits)

        min_matches = int(NUM_PERM * self.threshold)
        for cid in candidates:
            other = self.sigs[cid]
            matches = sum(1 for x, y in zip(sig, other) if x == y)
            if matches >= min_matches:
                return True

        doc_id = len(self.sigs)
        self.sigs.append(sig)
        for b_idx, bk in enumerate(band_keys):
            self.buckets[b_idx][bk].append(doc_id)
        return False


def load_old_decoder(vocab_path: Path):
    with vocab_path.open("r", encoding="utf-8") as f:
        vocab = [line.rstrip("\r\n") for line in f]
    c2b = {vocab[16 + b]: b for b in range(256)}
    return [vocab[i].encode("utf-8") if i < 16 else bytes(c2b[ch] for ch in vocab[i]) for i in range(len(vocab))]


def detect_lang_6(s: str) -> str:
    """Fast deterministic 6-language + other classifier (en, ja, id, ko, zh, ar, other)."""
    sample = s[:1600]
    ja = ko = han = ar = cyr = ind_scr = lat = 0
    for ch in sample:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF:
            ja += 1
        elif (0xAC00 <= o <= 0xD7AF) or (0x1100 <= o <= 0x11FF):
            ko += 1
        elif 0x4E00 <= o <= 0x9FFF:
            han += 1
        elif 0x0600 <= o <= 0x06FF:
            ar += 1
        elif 0x0400 <= o <= 0x04FF:
            cyr += 1
        elif 0x0900 <= o <= 0x0D7F:
            ind_scr += 1
        elif (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A):
            lat += 1
    if ja >= 5:
        return "ja"
    if ko >= 5:
        return "ko"
    if han >= 12:
        return "zh"
    if ar >= 12:
        return "ar"
    if cyr >= 15 or ind_scr >= 15:
        return "other"
    if lat >= 25:
        low = " " + sample.lower() + " "
        id_hits = sum(1 for m in (" yang ", " dan ", " dengan ", " untuk ", " dari ", " dalam ", " pada ", " tidak ", " adalah ", " ini ", " saya ", " kamu ", " dia ") if m in low)
        en_hits = sum(1 for m in (" the ", " and ", " of ", " to ", " in ", " is ", " that ", " for ", " with ", " was ", " are ", " have ") if m in low)
        if id_hits >= 2 and id_hits >= en_hits:
            return "id"
        if en_hits >= 2:
            return "en"
    return "other"


def is_broken_ocr_table(s: str) -> bool:
    lines = [l for l in s.splitlines()[:80] if l.strip()]
    if len(lines) < 8:
        return False
    pipe_lines = sum(1 for l in lines if l.count("|") >= 2)
    if pipe_lines / len(lines) >= 0.45:
        digits = sum(1 for c in s[:2000] if c.isdigit() or c == "|")
        if digits / max(1, min(len(s), 2000)) >= 0.18:
            return True
    return False


def scrub_parallel_doc(doc: str, counters: dict) -> str | None:
    """
    Stage 1+3 specialized repair for 02e_multilingual_parallel:
      - Repairs mislabeled <|lang_ja|> tags on Indonesian/Korean/Arabic/Chinese targets!
      - Deduplicates repeated short subtitle/sentence pairs inside a parallel block!
      - Drops non-6-language pairs cleanly.
    """
    chunks = re.split(r"\n{2,}", doc.strip())
    kept = []
    seen_pairs: set[str] = set()
    tag_map = {"en": "<|lang_en|>", "ja": "<|lang_ja|>", "id": "<|lang_id|>", "ko": "<|lang_ko|>", "zh": "[ZH]", "ar": "[AR]"}

    for block in chunks:
        if "<|translate|>" not in block:
            continue
        left, right = block.split("<|translate|>", 1)
        left = left.strip()
        # Extract any existing <|lang_*|> tag on right side
        m = re.match(r"^\s*(<\|lang_[a-z]+\|>)\s*(.*)$", right, re.S)
        orig_tag = m.group(1) if m else ""
        target_txt = (m.group(2) if m else right).strip()
        if len(left) < 12 or len(target_txt) < 12:
            continue

        src_lang = detect_lang_6(left + " " + left)
        tgt_lang = detect_lang_6(target_txt + " " + target_txt)
        if src_lang == "other" or tgt_lang == "other":
            continue

        fixed_tag = tag_map[tgt_lang]
        if orig_tag and orig_tag != fixed_tag:
            counters["tag_repaired"] += 1

        pair_key = RE_WS.sub(" ", (left + "=>" + target_txt).lower())
        if pair_key in seen_pairs:
            counters["parallel_pair_deduped"] += 1
            continue
        seen_pairs.add(pair_key)
        kept.append(f"{left}\n<|translate|>{fixed_tag}\n{target_txt}")

    if len(kept) < 2:
        return None
    return "\n\n".join(kept)


def scrub_intra_doc_repetition(text: str, is_code: bool, global_para_counts: dict[str, int], counters: dict) -> str | None:
    """
    Stage 3: Remove duplicate paragraphs within a doc + global boilerplate paragraphs (>5x)
    + collapse long license headers in code + enforce Gopher/FineWeb repetition gates.
    """
    if is_code:
        new_t, n_sub = RE_LICENSE_HDR.subn("// [permissive-license-header]\n", text, count=1)
        if n_sub:
            text = new_t
            counters["license_hdr_collapsed"] += 1

    # Intra-doc paragraph dedup (preserve order)
    paras = text.split("\n\n")
    if len(paras) >= 3:
        seen_p: set[str] = set()
        clean_paras = []
        removed_p = 0
        for p in paras:
            ps = p.strip()
            if len(ps) >= 80:
                ph = hashlib.md5(RE_WS.sub(" ", ps.lower()).encode("utf-8", errors="ignore")).hexdigest()[:12]
                if ph in seen_p:
                    removed_p += 1
                    continue
                seen_p.add(ph)
                if len(ps) >= 200 and not is_code:
                    cnt = global_para_counts.get(ph, 0) + 1
                    global_para_counts[ph] = cnt
                    if cnt > 5:
                        counters["global_boilerplate_para_removed"] += 1
                        continue
            clean_paras.append(p)
        if removed_p:
            counters["intra_para_removed"] += removed_p
            text = "\n\n".join(clean_paras)

    # Line-level repetition gate (non-code)
    if not is_code:
        lines = [l.strip() for l in text.splitlines() if len(l.strip()) >= 20]
        if len(lines) >= 10:
            dup_line_frac = 1.0 - (len(set(lines)) / len(lines))
            if dup_line_frac > 0.30:
                counters["drop_line_rep"] += 1
                return None

    # 8-gram & top 5-gram degeneration gate
    words = text.split()
    if len(words) >= 80:
        w = words[:2000]
        ng8 = [tuple(w[i : i + 8]) for i in range(len(w) - 7)]
        dup_8g = 1.0 - (len(set(ng8)) / len(ng8))
        limit_8g = 0.35 if is_code else 0.20
        if dup_8g > limit_8g:
            counters["drop_ngram_rep"] += 1
            return None
        ng5 = collections.Counter(tuple(w[i : i + 5]) for i in range(len(w) - 4))
        top5_cnt = ng5.most_common(1)[0][1]
        if (top5_cnt * 5) / len(w) > (0.25 if is_code else 0.15):
            counters["drop_top5gram_loop"] += 1
            return None

    return text


def build_holdout_13gram_index(repo_root: Path) -> set[bytes]:
    """Stage 6: Load 13-gram hashes from any local holdout eval files for decontamination."""
    grams: set[bytes] = set()
    eval_dirs = [repo_root / "eval_data", repo_root / "data" / "gsm8k"]
    for ed in eval_dirs:
        if not ed.exists():
            continue
        for fp in ed.rglob("*.jsonl"):
            try:
                for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                    row = json.loads(line)
                    for k in ("question", "prompt", "text", "problem"):
                        v = row.get(k)
                        if isinstance(v, str):
                            ws = RE_WS.sub(" ", v.lower()).split()
                            for i in range(max(0, len(ws) - 12)):
                                grams.add(hashlib.md5(" ".join(ws[i : i + 13]).encode()).digest()[:8])
            except Exception:
                continue
    return grams


def has_holdout_contamination(text: str, holdout_13g: set[bytes]) -> bool:
    if not holdout_13g:
        return False
    ws = RE_WS.sub(" ", text[:8000].lower()).split()
    if len(ws) < 13:
        return False
    for i in range(0, len(ws) - 12, 3):
        if hashlib.md5(" ".join(ws[i : i + 13]).encode()).digest()[:8] in holdout_13g:
            return True
    return False


def iter_zst_docs(shard_path: Path, tok_bytes: list, max_raw_bytes: int):
    dctx = zstd.ZstdDecompressor()
    buf_ids = array.array("H")
    seen_first = False
    read_total = 0
    leftover = b""
    with shard_path.open("rb") as fh:
        with dctx.stream_reader(fh) as reader:
            while read_total < max_raw_bytes:
                chunk = reader.read(512 * 1024)
                if not chunk:
                    break
                read_total += len(chunk)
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
                        if len(buf_ids) > 0:
                            raw = b"".join(tok_bytes[t] for t in buf_ids)
                            yield len(buf_ids), raw.decode("utf-8", errors="replace")
                        buf_ids = array.array("H")
                        start = i + 1
                if seen_first and start < n:
                    buf_ids.extend(ids[start:n])
                    if len(buf_ids) > 200_000:
                        buf_ids = array.array("H")


def route_bucket(branch: str, text: str, lang: str) -> str | None:
    if branch == "02e_multilingual_parallel":
        return "mixed"
    if branch == "01a_formal_math_code":
        code_hits = sum(1 for p in ("#include", "int ", "void ", "return ", "function ", "const ", "class ", "struct ", "func ", "package ", "public ", "def ", "=>", "->", "};") if p in text[:3000])
        return "code" if code_hits >= 3 else "math"
    if branch in ("01b_natural_sciences", "01c_social_sciences", "01d_humanities", "01e_applied_sciences", "01f_interdisciplinary"):
        return {"en": "english", "ja": "japanese", "id": "indonesian", "ko": "korean", "zh": "chinese", "ar": "arabic"}.get(lang)
    if branch == "02b_id_fineweb":
        return "indonesian" if lang in ("id", "en") else None
    if branch in ("02b_ja_fineweb", "02b_ja_fineweb_b"):
        return "japanese" if lang == "ja" else None
    if branch == "02b_ko_fineweb":
        return "korean" if lang == "ko" else None
    if branch in ("02b_core4_id_en_ja_ko", "02c_macro9_world"):
        return {"en": "english", "ja": "japanese", "id": "indonesian", "ko": "korean", "zh": "chinese", "ar": "arabic"}.get(lang)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="7-Stage Zero-NSFW Structural Cleaner & 2-Level Deduplicator (Tier A 1.37B).")
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--out_dir", type=Path, default=Path(r"D:\transformer_175b_data\corpus_clean_pilot_98k"))
    ap.add_argument("--pilot_raw_mb_per_branch", type=int, default=24, help="Decompressed uint16 MB scanned per branch in pilot mode")
    args = ap.parse_args()

    t0 = time.time()
    repo_root = Path(r"C:\Users\naufa\Documents\transformer_1b_cuda")
    vocab_old = Path(r"D:\transformer_175b_data\tokenizer_v10_65k\vocab.txt")
    c175 = Path(r"D:\transformer_175b_data\corpus_175b")
    c50 = Path(r"D:\transformer_50b_ext\corpus_50b_ext")

    print(f"=== 7-Stage Zero-NSFW Cleaner ({args.mode.upper()} mode) -> {args.out_dir} ===", flush=True)
    tok_bytes = load_old_decoder(vocab_old)
    holdout_13g = build_holdout_13gram_index(repo_root)
    print(f"Loaded holdout 13-gram decontamination index: {len(holdout_13g):,} entries", flush=True)

    # All 13 active branches (excluding 02a and 02d long-tail!)
    active_branches = [
        ("175b", c175 / "01a_formal_math_code"),
        ("175b", c175 / "01b_natural_sciences"),
        ("175b", c175 / "01c_social_sciences"),
        ("175b", c175 / "01d_humanities"),
        ("175b", c175 / "01e_applied_sciences"),
        ("175b", c175 / "01f_interdisciplinary"),
        ("175b", c175 / "02b_core4_id_en_ja_ko"),
        ("175b", c175 / "02b_id_fineweb"),
        ("175b", c175 / "02b_ja_fineweb"),
        ("175b", c175 / "02b_ja_fineweb_b"),
        ("175b", c175 / "02b_ko_fineweb"),
        ("175b", c175 / "02c_macro9_world"),
        ("175b", c175 / "02e_multilingual_parallel"),
        ("50b_ext", c50 / "01a_formal_math_code"),
        ("50b_ext", c50 / "01b_natural_sciences"),
        ("50b_ext", c50 / "01c_social_sciences"),
        ("50b_ext", c50 / "01d_humanities"),
        ("50b_ext", c50 / "01e_applied_sciences"),
        ("50b_ext", c50 / "01f_interdisciplinary"),
        ("50b_ext", c50 / "02b_core4_id_en_ja_ko"),
        ("50b_ext", c50 / "02c_macro9_world"),
        ("50b_ext", c50 / "02e_multilingual_parallel"),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    buckets = ["english", "japanese", "indonesian", "korean", "chinese", "arabic", "code", "math", "mixed"]
    out_files = {}
    for b in buckets:
        p = args.out_dir / b / f"{b}_clean_{args.mode}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        out_files[b] = p.open("w", encoding="utf-8", buffering=4 * MB)

    exact_seen: set[bytes] = set()
    lsh_by_bucket = {b: FastMinHashLSH(jaccard_threshold=0.80) for b in buckets}
    global_para_counts: dict[str, int] = {}
    counters = collections.Counter()
    bucket_bytes = collections.Counter()
    bucket_docs = collections.Counter()

    try:
        for corpus_tag, bdir in active_branches:
            if not bdir.exists():
                continue
            shards = sorted(bdir.glob("*.tok.zst"))
            if not shards:
                continue
            if args.mode == "pilot":
                idxs = sorted({int(i * (len(shards) - 1) / min(3, len(shards) - 1)) for i in range(min(4, len(shards)))}) if len(shards) > 1 else [0]
                sel_shards = [shards[i] for i in idxs]
                per_shard_raw = (args.pilot_raw_mb_per_branch * MB) // len(sel_shards)
            else:
                sel_shards = shards
                per_shard_raw = 10_000_000_000

            b_in = b_kept = 0
            for shard in sel_shards:
                for old_tok_len, txt in iter_zst_docs(shard, tok_bytes, per_shard_raw):
                    counters["docs_in"] += 1
                    b_in += 1

                    # Stage 1: Normalize UTF-8 & strip control chars
                    txt = RE_CTRL.sub("", txt.replace("\r\n", "\n").replace("\r", "\n"))
                    txt = unicodedata.normalize("NFC", txt).strip()

                    # Stage 2: Structural Hygiene ONLY (NO NSFW filter!)
                    if "<unk>" in txt or "\ufffd" in txt:
                        counters["drop_unk_ufffd"] += 1
                        continue
                    is_parallel = (bdir.name == "02e_multilingual_parallel")
                    min_toks = 32 if (is_parallel or bdir.name == "01a_formal_math_code") else 64
                    if old_tok_len < min_toks or len(txt) < 80:
                        counters["drop_stub_short"] += 1
                        continue
                    if RE_CORRUPT_LETTER_RUN.search(txt[:4000]):
                        counters["drop_corrupt_char_run"] += 1
                        continue
                    txt = RE_ASCII_DIVIDER.sub(lambda m: m.group(1) * 16, txt)

                    # Stage 1b/3a: Parallel tag repair + pair dedup
                    if is_parallel:
                        repaired = scrub_parallel_doc(txt, counters)
                        if repaired is None:
                            counters["drop_parallel_non6lang_or_dup"] += 1
                            continue
                        txt = repaired
                        lang = "mixed"
                        bucket = "mixed"
                    else:
                        lang = detect_lang_6(txt)
                        bucket = route_bucket(bdir.name, txt, lang)
                        if bucket is None:
                            counters["drop_non6lang"] += 1
                            continue
                        is_code = (bucket == "code")
                        if not is_code and len(RE_HTML_SOUP.findall(txt[:4000])) >= 4:
                            counters["drop_html_soup"] += 1
                            continue
                        if not is_code and is_broken_ocr_table(txt):
                            counters["drop_broken_ocr_table"] += 1
                            continue

                        # Stage 3b: Intra-doc repetition & boilerplate scrubber
                        cleaned = scrub_intra_doc_repetition(txt, is_code, global_para_counts, counters)
                        if cleaned is None:
                            continue
                        txt = cleaned

                    # Stage 4a: Exact Normalized SHA-256 Deduplication
                    norm_key = RE_WS.sub(" ", txt.lower()).encode("utf-8", errors="ignore")
                    eh = hashlib.sha256(norm_key).digest()[:16]
                    if eh in exact_seen:
                        counters["drop_exact_dup"] += 1
                        continue
                    exact_seen.add(eh)

                    # Stage 4b: Fuzzy MinHash LSH Near-Duplicate (Jaccard >= 0.80)
                    if lsh_by_bucket[bucket].check_and_insert(txt):
                        counters["drop_minhash_near_dup"] += 1
                        continue

                    # Stage 6: Holdout 13-gram Decontamination
                    if has_holdout_contamination(txt, holdout_13g):
                        counters["drop_holdout_contam"] += 1
                        continue

                    # Stage 7: Emit spotless document
                    if "<|endoftext|>" in txt:
                        txt = txt.replace("<|endoftext|>", "")
                    rec = txt + DOC_SEP
                    nb = len(rec.encode("utf-8"))
                    out_files[bucket].write(rec)
                    bucket_bytes[bucket] += nb
                    bucket_docs[bucket] += 1
                    counters["docs_kept"] += 1
                    b_kept += 1

            print(f"  [{corpus_tag:7s}] {bdir.name:26s} | in={b_in:6d} -> kept={b_kept:6d} ({100*b_kept/max(1,b_in):5.1f}%)", flush=True)
    finally:
        for fh in out_files.values():
            fh.close()

    report = {
        "mode": args.mode,
        "elapsed_sec": round(time.time() - t0, 1),
        "nsfw_filtered_docs": 0,
        "counters": dict(counters),
        "buckets": {
            b: {"docs": bucket_docs[b], "mib": round(bucket_bytes[b] / MB, 2)}
            for b in buckets
        },
        "total_clean_mib": round(sum(bucket_bytes.values()) / MB, 2),
    }
    rep_path = args.out_dir / "cleaning_telemetry_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== CLEANING COMPLETE in {report['elapsed_sec']}s -> {args.out_dir} ===", flush=True)
    print(f"  Total in={counters['docs_in']:,} -> kept={counters['docs_kept']:,} ({100*counters['docs_kept']/max(1,counters['docs_in']):.1f}%) | Clean output: {report['total_clean_mib']:.2f} MiB", flush=True)
    print(f"  NSFW filtered: 0 (policy respected) | Tags repaired: {counters['tag_repaired']:,} | Parallel pairs deduped: {counters['parallel_pair_deduped']:,}", flush=True)
    print(f"  Drops: stub={counters['drop_stub_short']:,}, non6lang={counters['drop_non6lang']:,}, exact_dup={counters['drop_exact_dup']:,}, minhash_near_dup={counters['drop_minhash_near_dup']:,}, line_rep={counters['drop_line_rep']:,}, ngram_rep={counters['drop_ngram_rep']:,}, ocr={counters['drop_broken_ocr_table']:,}, unk={counters['drop_unk_ufffd']:,}, char_run={counters['drop_corrupt_char_run']:,}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
