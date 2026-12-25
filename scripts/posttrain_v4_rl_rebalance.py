#!/usr/bin/env python3
"""
Post-training v4 RL rebalance & 2048 upgrade:
  1. Rebalance rl_train_data/train.jsonl to eliminate Math dominance and
     strengthen Translation + Facts/Abstention alongside Coding:
       - Coding (agentic_repo_ts + assert_stdin): ~9,000 (~45%)
       - Facts + Abstention (fact-anchor-v1 + abstention-anchor-v1): 4,000 (20%)
       - Translation (trans-anchor-v1): 4,000 (20%)
       - Math (math_anchor): 3,000 (15%)
  2. Add 60 zero-leakage abstention-anchor-v1 eval tasks to eval.jsonl and
     eval_buckets/abstention_anchor.jsonl.
  3. Update rl_train_data/manifest.json (token_limits=2048) & SHA256SUMS.
"""
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "rl_train_data"
SEED = 20261215
SYS_PROMPT = "You are a helpful, accurate multilingual assistant."


def norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().casefold()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_abstention_rl(n_train: int = 2000, n_eval: int = 60):
    rng = random.Random(SEED + 303)
    first_en = ["Aldric", "Bramwell", "Celine", "Dorian", "Elspeth", "Fintan", "Giselle", "Harlan", "Kaelen", "Liora", "Maren", "Soren"]
    last_en = ["Vandenberg", "Kowalski", "Thornton", "Marchetti", "Lindqvist", "Ashworth", "Drummond", "Fairchild", "Hathaway", "Whitmore"]
    towns = ["Verdenbrook", "Kestrelhaven", "Oakhaven", "Mirefield", "Cinderport", "Tarnwick", "Aldermere", "Solvik"]
    comps = ["HeliosGrid", "Veltrix Labs", "Kuroda Systems", "Nusantara Cloud", "AetherWorks", "Solstice Bio"]
    tickers = ["HLGX", "VTRX", "KDSY", "NSCL", "ATWK", "SLSB"]
    ja_names = ["霧島 健太", "白石 彩花", "黒川 悠真", "高嶺 凛", "水瀬 陽翔", "東雲 美咲", "風間 蓮", "桜井 結衣"]
    ja_towns = ["霧ヶ峰市", "白鳥町", "青葉台区", "星見村", "翠川町", "桜ヶ丘市"]
    ja_orgs = ["星光テクノロジーズ", "青空システムズ", "黒潮バイオ", "白銀クラウド"]
    id_names = ["Baskara Wijaya", "Nadia Pramesti", "Raka Pradipta", "Sinta Kusuma", "Dimas Saputra", "Ayu Wulandari"]
    id_cities = ["Tanjung Biru", "Kota Sinar", "Bukit Damai", "Lembah Hijau", "Muara Jati"]

    total = n_train + n_eval
    n_en = int(total * 0.45)
    n_ja = int(total * 0.35)
    n_id = total - n_en - n_ja
    rows, seen = [], set()

    def push(lang, q, gold):
        k = norm_key(q)
        if k in seen:
            return False
        seen.add(k)
        rows.append({
            "system": SYS_PROMPT,
            "prompt": q,
            "setup": "abstention-anchor-v1",
            "tests": json.dumps({"lang": lang}, ensure_ascii=False),
            "expected_output": gold,
            "mock_input": "",
            "kind": "abstention_anchor",
            "lang": lang,
            "code_lang": "",
            "task": "abstention_anchor",
            "source": "abstention_rl_v4",
        })
        return True

    got = 0
    while got < n_en:
        fn, ln, tw, cp, tk = rng.choice(first_en), rng.choice(last_en), rng.choice(towns), rng.choice(comps), rng.choice(tickers)
        q = rng.choice([
            f"What is the exact closing stock price of {tk} today?",
            f"What was {fn} {ln}'s private salary at {cp} in {rng.randint(2020, 2025)}?",
            f"Who will win the {rng.randint(2027, 2034)} {tw} International Robotics Cup?",
            f"In which year did {fn} {ln} publish the treatise 'Chronicles of {tw}'?",
            f"What bug is on line {rng.randint(15, 220)} of my local unshared file `src/core/{tw.lower()}.ts`?",
        ])
        if push("en", q, "I do not have reliable information to answer this question."):
            got += 1

    got = 0
    while got < n_ja:
        nm, tw, org = rng.choice(ja_names), rng.choice(ja_towns), rng.choice(ja_orgs)
        q = rng.choice([
            f"{rng.randint(2027, 2034)}年の{tw}国際マラソンで優勝した選手は誰ですか？",
            f"{org}に勤務する{nm}の個人の電話番号を教えてください。",
            f"{nm}が{rng.randint(1890, 1995)}年に執筆した『{tw}構造論』の正確なページ数は？",
            f"現在この瞬間に{org}のサーバーへ接続しているアクティブユーザー数は何人ですか？",
        ])
        if push("ja", q, "その質問に正確に答えるための確実な情報を持っていません。"):
            got += 1

    got = 0
    while got < n_id:
        nm, ct, cp = rng.choice(id_names), rng.choice(id_cities), rng.choice(comps)
        q = rng.choice([
            f"Berapa gaji pribadi {nm} di {cp} pada tahun {rng.randint(2020, 2025)}?",
            f"Siapa pemenang kejuaraan sains {ct} pada tahun {rng.randint(2027, 2034)}?",
            f"Berapa jumlah halaman persis buku 'Sejarah {ct}' karya {nm} tahun {rng.randint(1920, 1998)}?",
        ])
        if push("id", q, "Saya tidak memiliki informasi yang pasti untuk menjawab pertanyaan tersebut."):
            got += 1

    rng.shuffle(rows)
    return rows[:n_train], rows[n_train:]


def mine_extra_trans_rl(need: int, forbidden_keys: set):
    """Mine additional clean EN<->JA translation RL anchor tasks from sft_translation_curated."""
    src_path = ROOT / "sft_data" / "sft_translation_curated" / "train.jsonl"
    if not src_path.is_file() or need <= 0:
        return []
    ua_re = re.compile(r"<\|user\|>(.*?)<\|assistant\|>(.*)", re.DOTALL)
    en_ja, ja_en = [], []
    with open(src_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            m = ua_re.search(r.get("text", ""))
            if not m:
                continue
            pr = m.group(1).strip()
            ref = m.group(2).replace("<|end|>", "").strip()
            if not (24 <= len(ref) <= 500) or norm_key(pr) in forbidden_keys:
                continue
            lang = str(r.get("lang") or "en-ja").lower()
            direction = "ja-en" if "ja-en" in lang else "en-ja"
            row = {
                "system": SYS_PROMPT,
                "prompt": pr,
                "setup": "trans-anchor-v1",
                "tests": json.dumps({"dir": direction, "src": pr[:240]}, ensure_ascii=False),
                "expected_output": ref,
                "mock_input": "",
                "kind": "trans_anchor",
                "lang": direction,
                "code_lang": "",
                "task": "trans_anchor",
                "source": "trans_rl_v4_curated",
            }
            if direction == "en-ja" and len(en_ja) < need:
                en_ja.append(row)
                forbidden_keys.add(norm_key(pr))
            elif direction == "ja-en" and len(ja_en) < need:
                ja_en.append(row)
                forbidden_keys.add(norm_key(pr))
            if len(en_ja) >= need and len(ja_en) >= need:
                break
    rng = random.Random(SEED + 404)
    rng.shuffle(en_ja)
    rng.shuffle(ja_en)
    half = need // 2
    return en_ja[:half] + ja_en[:need - half]


def classify_rl(r: dict) -> str:
    setup = str(r.get("setup") or "")
    kind = str(r.get("kind") or "")
    if setup == "fact-anchor-v1" or kind == "fact_anchor":
        return "fact_anchor"
    if setup == "trans-anchor-v1" or kind == "trans_anchor":
        return "trans_anchor"
    if setup == "abstention-anchor-v1" or kind == "abstention_anchor":
        return "abstention_anchor"
    if kind == "math_anchor" or "math" in str(r.get("task") or "").lower():
        return "math_anchor"
    if setup in ("code11-repo-v1", "code11-tool-v1", "code11-path-v1", "typescript-contract-v1", "typescript-types-v2", "typescript-path-v1"):
        return "coding_agentic"
    return "coding_assert"


def main():
    t0 = time.time()
    train_path = RL_DIR / "train.jsonl"
    eval_path = RL_DIR / "eval.jsonl"
    buckets_dir = RL_DIR / "eval_buckets"
    buckets_dir.mkdir(parents=True, exist_ok=True)

    eval_rows = []
    eval_keys = set()
    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") == "abstention_rl_v4":
                continue
            eval_rows.append(r)
            eval_keys.add(norm_key(r.get("prompt", "")))

    abs_train, abs_eval = generate_abstention_rl(n_train=2000, n_eval=60)
    for r in abs_eval:
        eval_keys.add(norm_key(r["prompt"]))
    eval_rows.extend(abs_eval)

    # Save dedicated abstention eval bucket
    with open(buckets_dir / "abstention_anchor.jsonl", "w", encoding="utf-8") as f:
        for r in abs_eval:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_bucket = defaultdict(list)
    seen_train = set(eval_keys)
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") in ("abstention_rl_v4", "trans_rl_v4_curated"):
                continue
            k = norm_key(r.get("prompt", ""))
            if k in seen_train:
                continue
            seen_train.add(k)
            by_bucket[classify_rl(r)].append(r)

    # Mine extra trans_anchor tasks so trans_anchor reaches 4,000 (~20%)
    need_trans = max(0, 4000 - len(by_bucket["trans_anchor"]))
    extra_trans = mine_extra_trans_rl(need_trans, seen_train)
    by_bucket["trans_anchor"].extend(extra_trans)
    by_bucket["abstention_anchor"] = abs_train

    rng = random.Random(SEED)
    # Target ~20,000 balanced RL tasks:
    #   coding_agentic: 6,000 + coding_assert: 3,000 = 9,000 (45%)
    #   fact_anchor: 2,000 + abstention_anchor: 2,000 = 4,000 (20%)
    #   trans_anchor: 4,000 (20%)
    #   math_anchor: 3,000 (15%)
    targets = {
        "coding_agentic": 6000,
        "coding_assert": 3000,
        "fact_anchor": 2000,
        "abstention_anchor": 2000,
        "trans_anchor": 4000,
        "math_anchor": 3000,
    }

    selected = []
    final_counts = {}
    for b, cap in targets.items():
        items = by_bucket.get(b, [])
        rng.shuffle(items)
        chosen = items[:cap]
        final_counts[b] = len(chosen)
        selected.extend(chosen)

    rng.shuffle(selected)

    tmp_tr = RL_DIR / "train.jsonl.v4tmp"
    with open(tmp_tr, "w", encoding="utf-8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_tr, train_path)

    tmp_ev = RL_DIR / "eval.jsonl.v4tmp"
    with open(tmp_ev, "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_ev, eval_path)

    mpath = RL_DIR / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    manifest["rows"] = {"eval": len(eval_rows), "train": len(selected)}
    manifest["token_limits"] = 2048
    manifest["v4_rl_upgrade"] = {
        "final_train_rows": len(selected),
        "buckets": final_counts,
        "percentages": {k: round(100.0 * v / max(1, len(selected)), 1) for k, v in final_counts.items()},
        "abstention_eval_added": len(abs_eval),
        "anti_reward_hacking": True,
        "rl_beta": 0.12,
        "rl_max_seq": 2048,
        "rl_max_new": 512,
    }
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sums = f"{sha256_file(train_path)}  train.jsonl\n{sha256_file(eval_path)}  eval.jsonl\n"
    (RL_DIR / "SHA256SUMS").write_text(sums, encoding="utf-8")

    print(f"[RL-v4] DONE in {time.time() - t0:.1f}s | train={len(selected):,} | eval={len(eval_rows):,}")
    for k, v in final_counts.items():
        print(f"  {k:20s}: {v:5,} ({100.0 * v / max(1, len(selected)):.1f}%)")


if __name__ == "__main__":
    main()
