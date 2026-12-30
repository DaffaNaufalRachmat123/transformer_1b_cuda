#!/usr/bin/env python3
"""preflight_pretrain.py — verify tokenizer + corpus before burning GPU hours.

Every check here exists because the corresponding failure was silent: a corpus
bucket whose only file was a dangling symlink, a merges.txt whose '#' rules were
dropped by the text loader, a --max_seq the dataset ignored. Run it before every
pretraining job.

    python3 scripts/preflight_pretrain.py \
        --vocab_dir vocab_7 --bpe bpe_v7.bin --data_dir data/corpus_pretrain_v8

Exit code 0 = safe to train, 1 = at least one check failed.
"""

import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    BOS_ID,
    CLKT_TOKENIZER_FIXTURES,
    END_ID,
    PAD_ID,
    SCHEMA_VERSION,
    collect_tw_overrides,
    compute_run_fingerprint,
    file_sha256,
    stable_sha256,
)

DOC_SEP = "<|endoftext|>"
BUCKETS_5 = ("english", "japanese", "code", "math", "mixed")
BUCKETS_9 = ("english", "indonesian", "chinese", "japanese", "korean", "arabic", "code", "math", "mixed")
BUCKETS = BUCKETS_9
# Measured with vocab_10 (98,304) over real corpus samples; keep in sync with pretrain_dataset.h
BYTES_PER_TOKEN = {
    "english": 3.643, "indonesian": 4.168, "chinese": 2.849,
    "japanese": 3.752, "korean": 3.426, "arabic": 3.244,
    "code": 3.040, "math": 3.562, "mixed": 3.500,
}
TARGET_SHARE_5 = {"english": 0.27, "japanese": 0.30, "code": 0.19, "math": 0.15, "mixed": 0.09}
# Plan v3.5 (260B): Weighted-average 260B 9-bucket shares across Stage 0 (152B) + Stage 1 (83B) + Stage 2 (25B)
TARGET_SHARE_9 = {
    "english": 0.121, "indonesian": 0.094, "chinese": 0.108,
    "japanese": 0.116, "korean": 0.122, "arabic": 0.168,
    "code": 0.133, "math": 0.093, "mixed": 0.045,
}
TARGET_SHARE = TARGET_SHARE_9
SPECIALS = ["<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>",
            "<|code|>", "<|/code|>", "<|translate|>", "<|summary|>",
            "<|think|>", "<|/think|>", "<|lang_id|>", "<|lang_en|>",
            "<|lang_ja|>", "<|lang_ko|>", "<|pad|>"]

PROBES = {
    "EN": "The mitochondria is the powerhouse of the cell.",
    "ID": "Kecerdasan buatan membantu peneliti menganalisis data genomik secara cepat dan akurat.",
    "ZH": "在现代自然语言处理中，长上下文注意力机制能够有效捕捉跨段落的语义依赖。",
    "JA": "日本語の自然言語処理において、形態素解析は重要な前処理ステップです。",
    "KO": "한국어 자연어 처리에서는 교착어의 형태소 분석과 문맥 이해가 매우 중요합니다.",
    "AR": "يُعدّ فهم السياق الطويل في نماذج اللغة الكبيرة خطوةً أساسيةً لتحسين الاستدلال العلمي.",
    "CODE": "#!/usr/bin/env python3\n# fib\ndef fib(n):\n    return n if n < 2 else fib(n-1)+fib(n-2)\n",
    "MATH": "Let $f(x)=\\int_0^x e^{-t^2}dt$. Then $f'(x)=e^{-x^2}$.",
}

ok = True


def check(cond, msg, detail=""):
    global ok
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}" + (f" — {detail}" if detail else ""))
    if not cond:
        ok = False
    return cond


def warn(msg, detail=""):
    print(f"  [WARN] {msg}" + (f" — {detail}" if detail else ""))


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (ROOT / path)


def load_merges_from_text(vocab_dir: Path, tok2id):
    """Mirrors BPEEncoder::load_text (CRLF-safe, preserves '#' merges)."""
    merges = {}
    dropped_if_buggy = 0
    for line in (vocab_dir / "merges.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#version:"):
            continue
        sp = line.find(" ")
        if sp < 0:
            continue
        left, right = line[:sp], line[sp + 1:]
        a, b, m = tok2id.get(left), tok2id.get(right), tok2id.get(left + right)
        if None in (a, b, m):
            continue
        merges[(a, b)] = m
        if line[0] == "#":
            dropped_if_buggy += 1
    return merges, dropped_if_buggy


def _read_exact(f, n: int, label: str) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError(f"truncated binary while reading {label} (got {len(buf)}/{n} bytes)")
    return buf


def load_merges_from_bin(path: Path):
    with path.open("rb") as f:
        if _read_exact(f, 4, "magic")[:3] != b"BP2":
            raise ValueError("bad magic (expected BP2)")
        (vs,) = struct.unpack("<i", _read_exact(f, 4, "vocab_size"))
        if vs < 0 or vs > 10_000_000:
            raise ValueError(f"invalid vocab_size={vs}")
        toks = []
        for idx in range(vs):
            (n,) = struct.unpack("<i", _read_exact(f, 4, f"tok_len[{idx}]"))
            if n < 0 or n > 1_000_000:
                raise ValueError(f"invalid token length={n} at id={idx}")
            toks.append(_read_exact(f, n, f"tok[{idx}]").decode("utf-8", "replace"))
        (nm,) = struct.unpack("<i", _read_exact(f, 4, "merge_count"))
        if nm < 0 or nm > 10_000_000:
            raise ValueError(f"invalid merge_count={nm}")
        tok2id = {t: i for i, t in enumerate(toks)}
        merges = {}
        for idx in range(nm):
            a, b = struct.unpack("<ii", _read_exact(f, 8, f"merge[{idx}]"))
            if not (0 <= a < vs and 0 <= b < vs):
                raise ValueError(f"out-of-range merge ({a}, {b}) at idx={idx} (vocab={vs})")
            m = tok2id.get(toks[a] + toks[b])
            if m is not None:
                merges[(a, b)] = m
    return toks, merges


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab_dir", default="vocab_10")
    ap.add_argument("--bpe", default="bpe_v10.bin")
    ap.add_argument("--arch_config", default="config_1b.json")
    ap.add_argument("--data_dir", default="data/corpus_180b_6lang")
    ap.add_argument("--max_seq", type=int, default=4096,
                    help="if >0, also report the sequence count at this seq_len")
    ap.add_argument("--model_vocab", type=int, default=0,
                    help="override expected vocab_size (0 = read from --arch_config, fallback 98304)")
    ap.add_argument("--params", type=float, default=1.374e9,
                    help="parameter count for token budget [Tier A 1.374B]")
    ap.add_argument("--tokens_per_param", type=float, default=131.0,
                    help="target tokens/param (~131 for 180B on 1.374B)")
    ap.add_argument('--extension_anchor', type=int,
                    help='Validate extension buckets and show remaining budget from anchor')
    ap.add_argument('--clkt_manifest', default="",
                    help='Optional CLKT manifest JSON to validate and record in run.json (P0.03)')
    ap.add_argument('--run_json', default="",
                    help='Write reproducible run.json fingerprint before training (P0.05)')
    ap.add_argument('--dataset_check_bin', default="",
                    help='Optional path to compiled dataset_check binary for Python vs C++ ID parity')
    ap.add_argument('--seed', type=int, default=42,
                    help='Training seed recorded in run.json')
    ap.add_argument('--world_size', type=int, default=1,
                    help='World size recorded in run.json')
    args = ap.parse_args()

    expected_vocab = args.model_vocab
    if expected_vocab <= 0:
        cfg_path = _resolve(args.arch_config)
        if cfg_path.is_file():
            try:
                expected_vocab = int(json.loads(cfg_path.read_text(encoding="utf-8")).get("vocab_size", 98304))
            except Exception as e:
                warn(f"could not parse {cfg_path}: {e}")
                expected_vocab = 98304
        else:
            expected_vocab = 98304

    vocab_dir = _resolve(args.vocab_dir)
    print(f"\n=== tokenizer: {args.vocab_dir} ===")
    if not check((vocab_dir / "vocab.txt").exists(), "vocab.txt present"):
        return 1
    toks = (vocab_dir / "vocab.txt").read_text(encoding="utf-8").splitlines()
    tok2id = {t: i for i, t in enumerate(toks)}

    check(len(toks) == len(set(toks)), "no duplicate token strings",
          f"{len(toks) - len(set(toks))} duplicates")
    check(len(toks) == expected_vocab, "vocab size matches model",
          f"{len(toks)} vs {expected_vocab}")
    check(toks[:16] == SPECIALS, "special tokens occupy ids 0..15",
          str(toks[:5]))

    text_merges, hash_merges = load_merges_from_text(vocab_dir, tok2id)
    print(f"  ... {len(text_merges)} merges from merges.txt "
          f"({hash_merges} of them start with '#')")

    bpe_path = _resolve(args.bpe)
    if bpe_path.exists():
        try:
            bin_toks, bin_merges = load_merges_from_bin(bpe_path)
            check(bin_toks == toks, "bpe binary vocab == vocab.txt")
            check(set(bin_merges) == set(text_merges),
                  "bpe binary merges == merges.txt merges",
                  f"binary={len(bin_merges)} text={len(text_merges)}; "
                  f"missing from text: {len(set(bin_merges) - set(text_merges))}")
        except Exception as e:
            check(False, f"bpe binary '{args.bpe}' valid", str(e))
    else:
        warn(f"{args.bpe} not found — the trainer will use --vocab_dir")

    # Byte coverage: ids 16..271 must be the 256 byte tokens or arbitrary UTF-8
    # cannot round-trip.
    check(len(set(toks[16:272])) == 256, "256 byte-level base tokens present")

    print("\n=== tokenizer probes (bytes per token) ===")
    enc = None
    try:
        from bpe_reference import BPEReference
        enc = BPEReference(vocab_dir)
        for name, s in PROBES.items():
            ids = enc.encode(s)
            rt = enc.decode(ids, skip_special=False) == s
            nb = len(s.encode())
            print(f"  {name:5s} {nb:5d} B -> {len(ids):4d} tok "
                  f"({nb/max(1,len(ids)):.2f} B/tok) roundtrip={'ok' if rt else 'BROKEN'}")
            check(rt, f"{name} round-trips through encode/decode")
    except Exception as e:  # noqa: BLE001 - preflight must report, not crash
        check(False, "reference tokenizer available for probes", str(e))

    # P0.03: CLKT 6-tag, translate marker, sentinel, whitespace & multibyte fixtures
    print("\n=== CLKT tokenizer parity fixtures (P0.03) ===")
    clkt_fixture_ids = {}
    if enc is not None:
        for fx in CLKT_TOKENIZER_FIXTURES:
            fname, ftext = fx["name"], fx["text"]
            ids_plain = enc.encode(ftext, add_bos=False, add_eos=False)
            ids_wrapped = enc.encode(ftext, add_bos=True, add_eos=True)
            rt_plain = enc.decode(ids_plain, skip_special=False) == ftext
            rt_wrapped = (
                len(ids_wrapped) == len(ids_plain) + 2
                and ids_wrapped[0] == BOS_ID
                and ids_wrapped[-1] == END_ID
                and ids_wrapped[1:-1] == ids_plain
            )
            check(rt_plain, f"CLKT fixture '{fname}' round-trips (skip_special=False)")
            check(rt_wrapped, f"CLKT fixture '{fname}' BOS/END wrapping matches plain IDs")
            # Ensure [ZH] and [AR] stay normal text tokens (>=16), never allocating ID 16/17 as specials
            if fname in ("tag_zh", "tag_ar"):
                check(all(t >= 16 for t in ids_plain),
                      f"CLKT fixture '{fname}' uses no special IDs < 16 (preserves vocab_10 IDs)")
            if fname == "pad_marker":
                check(ids_plain == [PAD_ID], f"CLKT pad_marker encodes to PAD_ID={PAD_ID}", str(ids_plain))
            clkt_fixture_ids[fname] = {"plain": ids_plain, "wrapped": ids_wrapped}

        # Optional C++ runtime parity check via dataset_check --encode_clkt_fixtures
        if args.dataset_check_bin:
            dc_bin = _resolve(args.dataset_check_bin)
            if check(dc_bin.is_file(), "dataset_check binary exists", str(dc_bin)):
                src_arg = str(bpe_path if bpe_path.exists() else vocab_dir)
                proc = subprocess.run(
                    [str(dc_bin), "--encode_clkt_fixtures", src_arg],
                    capture_output=True, text=True, timeout=60,
                )
                if check(proc.returncode == 0, "dataset_check --encode_clkt_fixtures exited 0", proc.stderr.strip()):
                    try:
                        cpp_fx = json.loads(proc.stdout)
                        for fx in CLKT_TOKENIZER_FIXTURES:
                            fname = fx["name"]
                            py_rec = clkt_fixture_ids[fname]
                            cpp_rec = cpp_fx.get(fname, {})
                            check(
                                cpp_rec.get("plain") == py_rec["plain"]
                                and cpp_rec.get("wrapped") == py_rec["wrapped"],
                                f"Python vs C++ ID parity for '{fname}'",
                            )
                    except Exception as e:
                        check(False, "parse dataset_check JSON output", str(e))

    clkt_manifest_obj = None
    clkt_manifest_hash = None
    if args.clkt_manifest:
        print(f"\n=== CLKT manifest: {args.clkt_manifest} ===")
        mpath = _resolve(args.clkt_manifest)
        if check(mpath.is_file(), "CLKT manifest exists", str(mpath)):
            try:
                clkt_manifest_obj = json.loads(mpath.read_text(encoding="utf-8"))
                clkt_manifest_hash = file_sha256(mpath)
                check(isinstance(clkt_manifest_obj, dict), "CLKT manifest is a JSON object")
                # BUG-01 / BUG-17: Mandatory fresh, training-eligible leakage audit + indexed/fact shard hash check
                audit_report = clkt_manifest_obj.get("leakage_audit_report")
                idx_shards = clkt_manifest_obj.get("indexed_shards") or []
                fact_shards = clkt_manifest_obj.get("fact_shards") or []
                if check(bool(audit_report), "CLKT manifest declares mandatory leakage_audit_report"):
                    from audit_crosslingual_leakage import verify_audit_report_freshness
                    apath = _resolve(audit_report)
                    dpath = _resolve(args.data_dir)
                    fresh_ok, fresh_errs = verify_audit_report_freshness(
                        apath,
                        base_dir=ROOT,
                        expected_corpus=(dpath if dpath.is_dir() else None),
                        expected_indexed_shards=list(idx_shards) + list(fact_shards),
                    )
                    check(fresh_ok, "CLKT leakage audit fresh, non-empty, and eligible_for_training",
                          "; ".join(fresh_errs))
                # BUG-04: Enforce indexed_shards presence when paired treatment requires them
                paired_req = clkt_manifest_obj.get("paired_required", True)
                if paired_req:
                    check(len(idx_shards) > 0, "CLKT paired manifest declares >=1 indexed_shards")
            except Exception as e:
                check(False, "CLKT manifest valid JSON", str(e))

    print(f"\n=== corpus: {args.data_dir} ===")
    data_dir = _resolve(args.data_dir)
    if not check(data_dir.is_dir(), "corpus directory exists", str(data_dir)):
        return 1

    bucket_bytes = {}
    is_tier_a_9 = any((data_dir / k).is_dir() for k in ("indonesian", "korean", "chinese", "arabic"))
    is_clkt_pilot_prose = bool(
        clkt_manifest_obj
        and clkt_manifest_obj.get("mode") == "pilot"
        and is_tier_a_9
        and not (data_dir / "code").is_dir()
        and not (data_dir / "math").is_dir()
    )
    extension = [k for k in ('code_ts', 'code_go', 'code_py') if (data_dir / k).is_dir()]
    if is_clkt_pilot_prose:
        base_buckets = ("english", "indonesian", "chinese", "japanese", "korean", "arabic", "mixed")
    else:
        base_buckets = BUCKETS_9 if is_tier_a_9 else BUCKETS_5
    buckets = (*base_buckets, *extension)
    remaining = 11_500_000_000 - (args.extension_anchor if args.extension_anchor is not None else 5_010_000_000)
    if args.extension_anchor is not None:
        if not 5_000_000_000 <= args.extension_anchor < 10_000_000_000:
            ap.error('invalid first extension anchor')
        check(len(extension) == 3, 'all three extension directories present')
    target_share = (TARGET_SHARE_9 if is_tier_a_9 else TARGET_SHARE_5).copy()
    if is_clkt_pilot_prose:
        raw_p = {k: target_share[k] for k in base_buckets}
        s_p = sum(raw_p.values())
        target_share = {k: v / s_p for k, v in raw_p.items()}
    bpt = BYTES_PER_TOKEN.copy()
    if extension:
        from collections import Counter
        counts = Counter()
        for file in (data_dir / 'code11_metadata').glob('*.json'):
            record = json.loads(file.read_text(encoding="utf-8"))
            counts.update(record.get('tokens', {}))
        shares = {'code_ts': counts['ts'] + counts['tsx'], 'code_go': counts['go'], 'code_py': counts['py']}
        extra = sum(shares.values()) / remaining
        base = {'english': .26, 'japanese': .30, 'code': .19, 'math': .14, 'mixed': .11} if args.extension_anchor is not None else target_share
        target_share = {k: v * (1 - extra) for k, v in base.items()}
        for k in extension:
            size = sum(f.stat().st_size for f in (data_dir / k).glob('*.txt') if f.is_file())
            bpt[k] = size / max(1, shares[k]) if size else 3.06
            target_share[k] = shares[k] / remaining
            check(shares[k] > 0, f"{k} has a published native-token inventory")
    for b in buckets:
        d = data_dir / b
        if not d.is_dir():
            check(False, f"bucket '{b}' exists")
            bucket_bytes[b] = 0
            continue
        files = sorted(
            p for p in d.iterdir()
            if p.suffix.lower() in (".txt", ".jsonl", ".tsv")
        )
        dangling = [p for p in files if not p.exists()]
        valid_files = [p for p in files if p.is_file()]
        size = sum(p.stat().st_size for p in valid_files)
        bucket_bytes[b] = size
        check(size > 0, f"bucket '{b}' non-empty",
              f"{len(valid_files)} files, {size/1e9:.2f} GB")
        if dangling:
            check(False, f"bucket '{b}' has dangling symlinks", str(dangling))
        # Document separator check across up to 5 non-empty .txt shards
        txt_files = [p for p in valid_files if p.suffix.lower() == ".txt" and p.stat().st_size > 0]
        if txt_files:
            has_sep = False
            for tf in txt_files[:5]:
                with tf.open("r", encoding="utf-8", errors="replace") as fh:
                    head = fh.read(1 << 20)
                if any(ln.strip() == DOC_SEP for ln in head.splitlines()):
                    has_sep = True
                    break
            if b in ("code", "math") or b in extension:
                check(has_sep, f"bucket '{b}' uses the '{DOC_SEP}' separator")
            elif not has_sep:
                warn(f"bucket '{b}' has no document separator — "
                     f"it will be read one document per line")
        # Context-tier coverage check (4K..128K)
        tiers_seen = set()
        for fp in files:
            nm = fp.name.lower()
            for t in ("ctx4k", "ctx8k", "ctx16k", "ctx32k", "ctx64k", "ctx128k"):
                if f"_{t}" in nm:
                    tiers_seen.add(t)
            if "_128k" in nm or "longctx" in nm or "repos_topo" in nm:
                tiers_seen.add("ctx128k")
        if tiers_seen:
            missing_t = [t for t in ("ctx4k", "ctx8k", "ctx16k", "ctx32k", "ctx64k", "ctx128k") if t not in tiers_seen]
            if missing_t:
                warn(f"bucket '{b}' missing context-tier shards: {', '.join(missing_t)}")
            else:
                check(True, f"bucket '{b}' covers all 6 context tiers (4K..128K)")

    # ---- balance vs Chinchilla -------------------------------------------
    print(f"\n=== balance ({args.params/1e6:.0f}M params, "
          f"{args.tokens_per_param} tokens/param) ===")
    budget = remaining if args.extension_anchor is not None else args.params * args.tokens_per_param
    tokens = {b: bucket_bytes[b] / bpt[b] for b in buckets}
    total = sum(tokens.values())
    print(f"  {'bucket':9} {'GB':>7} {'tokens':>10} {'share':>7} {'target':>7} "
          f"{'epochs':>7}")
    for b in buckets:
        share = tokens[b] / max(1.0, total)
        want = target_share[b]
        ep = (budget * want) / tokens[b] if tokens[b] > 0 else float("inf")
        ep_s = "  empty" if tokens[b] <= 0 else f"{ep:7.2f}"
        print(f"  {b:9} {bucket_bytes[b]/1e9:7.2f} {tokens[b]/1e9:9.2f}B "
              f"{100*share:6.1f}% {100*want:6.1f}% {ep_s}")
    print(f"  {'TOTAL':9} {sum(bucket_bytes.values())/1e9:7.2f} "
          f"{total/1e9:9.2f}B  -> {'remaining extension' if args.extension_anchor is not None else 'Chinchilla'} budget {budget/1e9:.2f}B tokens "
          f"({budget/max(1.0,total):.2f} epochs)")

    check(total > 0, "corpus has tokens")
    for b in buckets:
        ep = (budget * target_share[b]) / max(1.0, tokens[b])
        if tokens[b] <= 0:
            continue
        if ep > 4.0:
            warn(f"bucket '{b}' would repeat {ep:.1f}x to hit its {100*target_share[b]:.0f}% "
                 f"share; above ~4 epochs that stops paying off")
    if args.max_seq:
        print(f"  ~{total/args.max_seq:,.0f} sequences of {args.max_seq} tokens")

    # P0.05: Write reproducible run.json snapshot if requested
    if args.run_json:
        run_json_path = _resolve(args.run_json)
        run_json_path.parent.mkdir(parents=True, exist_ok=True)
        git_rev = "unknown"
        try:
            r = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0:
                git_rev = r.stdout.strip()
        except Exception:
            pass
        cfg_path = _resolve(args.arch_config)
        # Strip --run_json output path from fingerprinted CLI so identical configs match
        fp_cli = []
        argv_tail = sys.argv[1:]
        i = 0
        while i < len(argv_tail):
            if argv_tail[i] == "--run_json":
                i += 2
                continue
            if argv_tail[i].startswith("--run_json="):
                i += 1
                continue
            fp_cli.append(argv_tail[i])
            i += 1
        run_payload = {
            "schema_version": SCHEMA_VERSION,
            "git_revision": git_rev,
            "vocab_dir": args.vocab_dir,
            "vocab_sha256": file_sha256(vocab_dir / "vocab.txt"),
            "merges_sha256": file_sha256(vocab_dir / "merges.txt"),
            "bpe_path": args.bpe,
            "bpe_sha256": file_sha256(bpe_path) if bpe_path.exists() else None,
            "arch_config": args.arch_config,
            "arch_config_sha256": file_sha256(cfg_path) if cfg_path.is_file() else None,
            "data_dir": args.data_dir,
            "clkt_manifest": args.clkt_manifest or None,
            "clkt_manifest_sha256": clkt_manifest_hash,
            "seed": args.seed,
            "world_size": args.world_size,
            "max_seq": args.max_seq,
            "effective_cli": fp_cli,
            "tw_weight_overrides": collect_tw_overrides(),
            "token_estimation": {
                "mode": "byte_estimate",
                "bucket_bytes": bucket_bytes,
                "estimated_tokens": {k: int(round(v)) for k, v in tokens.items()},
                "total_estimated_tokens": int(round(total)),
            },
            "tokenizer_fixture_sha256": stable_sha256(clkt_fixture_ids),
            "preflight_ok": ok,
        }
        run_payload["config_fingerprint"] = compute_run_fingerprint(run_payload)
        run_json_path.write_text(
            json.dumps(run_payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"  [RUN.JSON] wrote {run_json_path} (fingerprint={run_payload['config_fingerprint']})")

    print("\n" + ("PREFLIGHT OK" if ok else "PREFLIGHT FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
