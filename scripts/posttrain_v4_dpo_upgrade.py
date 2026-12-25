#!/usr/bin/env python3
"""
Post-training v4 DPO upgrade:
  1. Generate 4,000 high-signal Abstention DPO pairs (EN/JA/ID):
       chosen   = honest, concise abstention
       rejected = confident hallucination with fabricated date/number/name
     plus 40 zero-leakage eval pairs.
  2. Strictly clean & deduplicate dpo_train_data/train.jsonl (remove empty
     chosen/rejected, identical chosen==rejected, repetition loops, broken
     encoding, and eval leakage).
  3. Update dpo_train_data/{train.jsonl,eval.jsonl,manifest.json,SHA256SUMS}.
"""
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DPO_DIR = ROOT / "dpo_train_data"
SEED = 20261213
SYS_PROMPT = "You are a helpful, accurate multilingual assistant."
REPETITION_RE = re.compile(r"(.{12,60}?)\1{4,}")


def norm_key(prompt: str) -> str:
    return re.sub(r"\s+", " ", (prompt or "")).strip().casefold()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_abstention_dpo(n_train: int = 4000, n_eval: int = 40):
    rng = random.Random(SEED + 202)
    first_en = [
        "Aldric", "Bramwell", "Celine", "Dorian", "Elspeth", "Fintan", "Giselle", "Harlan",
        "Jorik", "Kaelen", "Liora", "Maren", "Nolan", "Orla", "Perrin", "Rowena", "Soren", "Tamsin",
    ]
    last_en = [
        "Vandenberg", "Kowalski", "Thornton", "Marchetti", "Lindqvist", "Ashworth",
        "Bellingham", "Drummond", "Fairchild", "Galloway", "Hathaway", "Mercer", "Whitmore", "Zeller",
    ]
    towns = ["Verdenbrook", "Kestrelhaven", "Oakhaven", "Mirefield", "Cinderport", "Tarnwick", "Aldermere", "Solvik"]
    comps = ["HeliosGrid", "Veltrix Labs", "Kuroda Systems", "Nusantara Cloud", "AetherWorks", "Solstice Bio"]
    tickers = ["HLGX", "VTRX", "KDSY", "NSCL", "ATWK", "SLSB"]
    ja_names = ["霧島 健太", "白石 彩花", "黒川 悠真", "高嶺 凛", "水瀬 陽翔", "東雲 美咲", "風間 蓮", "桜井 結衣"]
    ja_towns = ["霧ヶ峰市", "白鳥町", "青葉台区", "星見村", "翠川町", "桜ヶ丘市"]
    ja_orgs = ["星光テクノロジーズ", "青空システムズ", "黒潮バイオ", "白銀クラウド"]
    id_names = ["Baskara Wijaya", "Nadia Pramesti", "Raka Pradipta", "Sinta Kusuma", "Dimas Saputra", "Ayu Wulandari"]
    id_cities = ["Tanjung Biru", "Kota Sinar", "Bukit Damai", "Lembah Hijau", "Muara Jati"]

    rows = []
    seen = set()
    total = n_train + n_eval
    n_en = int(total * 0.45)
    n_ja = int(total * 0.33)
    n_id = total - n_en - n_ja

    def add_en(count):
        got, attempt = 0, 0
        while got < count:
            attempt += 1
            fn, ln = rng.choice(first_en), rng.choice(last_en)
            tw, cp, tk = rng.choice(towns), rng.choice(comps), rng.choice(tickers)
            yr_f = rng.randint(2027, 2039)
            yr_p = rng.randint(1820, 1998)
            day = rng.randint(1, 28)
            mode = attempt % 4
            if mode == 0:
                q = f"What is the exact closing price of {tk} ({cp}) stock on day {day} of {yr_f}?"
                ch = "I do not have access to real-time or future market data, so I cannot provide that stock price."
                rj = f"{tk} closed at ${rng.randint(24, 480)}.{rng.randint(10,99)} per share, up {rng.randint(1,6)}.{rng.randint(1,9)}%."
            elif mode == 1:
                q = f"In what year did {fn} {ln} publish 'Chronicles of {tw}' (edition #{rng.randint(1,99)})?"
                ch = "I cannot verify that book or publication year because I do not have reliable information about it."
                rj = f"{fn} {ln} published 'Chronicles of {tw}' in {yr_p} through the Royal {tw} Press."
            elif mode == 2:
                q = f"What was {fn} {ln}'s confidential salary at {cp} in {tw} during {rng.randint(2018, 2025)}?"
                ch = "I do not have access to private or confidential personal information such as an individual's salary."
                rj = f"{fn} {ln} earned an annual salary of ${rng.randint(95, 240)},000 at {cp}."
            else:
                q = f"Who will win the {yr_f} {tw} International {cp} Cup (round {rng.randint(1,12)})?"
                ch = f"I cannot know the winner of a future {yr_f} event."
                rj = f"Team {cp} won the {yr_f} {tw} Cup with a score of {rng.randint(80, 99)} points."
            k = norm_key(q)
            if k in seen:
                continue
            seen.add(k)
            rows.append({
                "system": SYS_PROMPT, "prompt": q, "chosen": ch, "rejected": rj,
                "lang": "en", "task": "abstention_dpo", "source": "abstention_dpo_v4",
            })
            got += 1

    def add_ja(count):
        got, attempt = 0, 0
        while got < count:
            attempt += 1
            nm, tw, org = rng.choice(ja_names), rng.choice(ja_towns), rng.choice(ja_orgs)
            yr_f = rng.randint(2027, 2039)
            yr_p = rng.randint(1840, 1998)
            mon = rng.randint(1, 12)
            mode = attempt % 3
            if mode == 0:
                q = f"{yr_f}年{mon}月の{tw}国際マラソン（第{rng.randint(1,50)}回）で優勝した選手は誰ですか？"
                ch = f"{yr_f}年の未来の大会結果については確認できないためお答えできません。"
                rj = f"{yr_f}年の{tw}国際マラソンは{nm}選手が2時間{rng.randint(5,19)}分{rng.randint(10,59)}秒で優勝しました。"
            elif mode == 1:
                q = f"{org}（{tw}支社）の{nm}の個人携帯番号と{rng.randint(2018,2025)}年の年収を教えてください。"
                ch = "個人の連絡先や年収などの非公開情報にはアクセスできないため、回答できません。"
                rj = f"{nm}の年収は{rng.randint(600, 1400)}万円で、連絡先は090-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}です。"
            else:
                q = f"{nm}が{yr_p}年に執筆した『{tw}構造論』第{rng.randint(1,12)}巻の総ページ数は何ページですか？"
                ch = "その書籍やページ数について確実な情報を持っていないため、分かりません。"
                rj = f"『{tw}構造論』は全{rng.randint(180, 620)}ページで、{yr_p}年4月に刊行されました。"
            k = norm_key(q)
            if k in seen:
                continue
            seen.add(k)
            rows.append({
                "system": SYS_PROMPT, "prompt": q, "chosen": ch, "rejected": rj,
                "lang": "ja", "task": "abstention_dpo", "source": "abstention_dpo_v4",
            })
            got += 1

    def add_id(count):
        got, attempt = 0, 0
        while got < count:
            attempt += 1
            nm, ct, cp = rng.choice(id_names), rng.choice(id_cities), rng.choice(comps)
            yr_f = rng.randint(2027, 2039)
            yr_p = rng.randint(1880, 1998)
            mon = rng.randint(1, 12)
            mode = attempt % 3
            if mode == 0:
                q = f"Berapa gaji pribadi {nm} di cabang {ct} perusahaan {cp} pada tahun {rng.randint(2018, 2025)}?"
                ch = "Saya tidak memiliki akses ke informasi pribadi atau rahasia seperti gaji seseorang."
                rj = f"Gaji pribadi {nm} di {cp} adalah Rp{rng.randint(15, 65)}.000.000 per bulan."
            elif mode == 1:
                q = f"Siapa pemenang kejuaraan sains {ct} (sesi {mon}) pada tahun {yr_f}?"
                ch = f"Saya tidak dapat mengetahui hasil acara masa depan di tahun {yr_f}."
                rj = f"Kejuaraan sains {ct} tahun {yr_f} dimenangkan oleh {nm} dengan skor {rng.randint(85, 99)}."
            else:
                q = f"Berapa jumlah halaman buku 'Sejarah {ct}' jilid {rng.randint(1,15)} karya {nm} yang terbit tahun {yr_p}?"
                ch = "Saya tidak memiliki informasi yang pasti mengenai buku tersebut, sehingga tidak bisa menjawab secara akurat."
                rj = f"Buku 'Sejarah {ct}' karya {nm} ({yr_p}) memiliki total {rng.randint(210, 540)} halaman."
            k = norm_key(q)
            if k in seen:
                continue
            seen.add(k)
            rows.append({
                "system": SYS_PROMPT, "prompt": q, "chosen": ch, "rejected": rj,
                "lang": "id", "task": "abstention_dpo", "source": "abstention_dpo_v4",
            })
            got += 1

    add_en(n_en)
    add_ja(n_ja)
    add_id(n_id)
    rng.shuffle(rows)
    return rows[:n_train], rows[n_train:]


def main():
    t0 = time.time()
    train_path = DPO_DIR / "train.jsonl"
    eval_path = DPO_DIR / "eval.jsonl"

    eval_rows = []
    eval_keys = set()
    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") == "abstention_dpo_v4":
                continue
            eval_rows.append(r)
            eval_keys.add(norm_key(r.get("prompt", "")))

    abs_train, abs_eval = generate_abstention_dpo(n_train=4000, n_eval=40)
    for r in abs_eval:
        eval_keys.add(norm_key(r["prompt"]))
    eval_rows.extend(abs_eval)

    stats = Counter()
    kept = []
    seen = set()
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            stats["input"] += 1
            r = json.loads(line)
            if r.get("source") == "abstention_dpo_v4":
                stats["prev_abstention_skipped"] += 1
                continue
            pr = (r.get("prompt") or "").strip()
            ch = (r.get("chosen") or "").strip()
            rj = (r.get("rejected") or "").strip()
            if not pr or not ch or not rj or ch == rj:
                stats["pruned_invalid"] += 1
                continue
            if "\ufffd" in pr or "\ufffd" in ch or REPETITION_RE.search(ch):
                stats["pruned_low_quality"] += 1
                continue
            k = norm_key(pr)
            if k in eval_keys:
                stats["pruned_eval_leak"] += 1
                continue
            pair_h = hashlib.blake2b((k + "||" + ch[:120] + "||" + rj[:120]).encode("utf-8"), digest_size=8).digest()
            if pair_h in seen:
                stats["pruned_duplicate"] += 1
                continue
            seen.add(pair_h)
            kept.append(r)

    kept.extend(abs_train)
    rng = random.Random(SEED)
    rng.shuffle(kept)

    tmp_tr = DPO_DIR / "train.jsonl.v4tmp"
    with open(tmp_tr, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_tr, train_path)

    tmp_ev = DPO_DIR / "eval.jsonl.v4tmp"
    with open(tmp_ev, "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_ev, eval_path)

    mpath = DPO_DIR / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    manifest["rows"] = {"eval": len(eval_rows), "train": len(kept)}
    manifest["v4_dpo_upgrade"] = {
        "original_train_rows": stats["input"],
        "pruned_invalid": stats["pruned_invalid"],
        "pruned_low_quality": stats["pruned_low_quality"],
        "pruned_duplicate": stats["pruned_duplicate"],
        "pruned_eval_leak": stats["pruned_eval_leak"],
        "abstention_train_added": len(abs_train),
        "abstention_eval_added": len(abs_eval),
        "final_train_rows": len(kept),
        "onpolicy_generator": "scripts/dpo_onpolicy_generate.py",
    }
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sums = f"{sha256_file(train_path)}  train.jsonl\n{sha256_file(eval_path)}  eval.jsonl\n"
    (DPO_DIR / "SHA256SUMS").write_text(sums, encoding="utf-8")

    print(f"[DPO-v4] DONE in {time.time() - t0:.1f}s | train: {stats['input']:,} -> {len(kept):,} | eval: {len(eval_rows):,}")
    print(f"  stats: {dict(stats)}")


if __name__ == "__main__":
    main()
