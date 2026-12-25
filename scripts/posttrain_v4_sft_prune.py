#!/usr/bin/env python3
"""
Post-training v4 SFT upgrade:
  1. Generate diverse, deterministic Abstention SFT examples (EN / JA / ID)
     + zero-leakage abstention eval holdout.
  2. Strictly filter & prune sft_train_data/train.jsonl (remove broken tags,
     encoding errors, repetition loops, exact/normalized prompt duplicates,
     and any eval leakage).
  3. Slim from ~1.09M noisy rows down to ~400K–420K ultra-clean, balanced rows:
       - Translation EN<->JA: 140,000 (70K EN->JA + 70K JA->EN, highest quality)
       - Coding (TS/TSX/Go/Py + Agentic Compacted): up to 125,000 (keeps 100% TS/TSX/Go/Py/compacted)
       - Facts / QA: 95,000 (unique fact_id prioritized, EN/JA balanced)
       - Abstention: 18,000 (EN 8K, JA 6K, ID 4K)
       - Math / Science: 40,000 (cleanest step-by-step)
  4. Atomically update sft_train_data/{train.jsonl,eval.jsonl,manifest.json,SHA256SUMS}.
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
SFT_DIR = ROOT / "sft_train_data"
SEED = 20261212

SYS_PROMPT = "You are a helpful, accurate multilingual assistant."
REPETITION_RE = re.compile(r"(.{12,60}?)\1{4,}")
USER_ASSIST_RE = re.compile(r"<\|user\|>(.*?)<\|assistant\|>(.*)", re.DOTALL)


def norm_prompt(text: str) -> str:
    m = USER_ASSIST_RE.search(text or "")
    u = m.group(1) if m else (text or "")
    u = re.sub(r"\s+", " ", u).strip().casefold()
    return u


def extract_ua(text: str):
    m = USER_ASSIST_RE.search(text or "")
    if not m:
        return None, None
    u = m.group(1).strip()
    a = m.group(2).replace("<|end|>", "").strip()
    return u, a


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_abstention_dataset(n_train: int = 18000, n_eval: int = 200):
    """Generate diverse, realistic unanswerable / out-of-scope QA rows in EN, JA, ID."""
    rng = random.Random(SEED + 101)

    first_en = [
        "Aldric", "Bramwell", "Celine", "Dorian", "Elspeth", "Fintan", "Giselle", "Harlan",
        "Ismene", "Jorik", "Kaelen", "Liora", "Maren", "Nolan", "Orla", "Perrin",
        "Quinlan", "Rowena", "Soren", "Tamsin", "Ulric", "Vesper", "Wren", "Yorick",
    ]
    last_en = [
        "Vandenberg", "Kowalski", "Thornton", "Marchetti", "Lindqvist", "Ashworth",
        "Bellingham", "Castellano", "Drummond", "Eversole", "Fairchild", "Galloway",
        "Hathaway", "Kensington", "Langley", "Mercer", "Northrup", "Oakhurst",
        "Pendleton", "Redgrave", "Sutherland", "Trelawney", "Whitmore", "Zeller",
    ]
    towns = [
        "Verdenbrook", "Kestrelhaven", "Oakhaven", "Mirefield", "Cinderport", "Bramford",
        "Tarnwick", "Aldermere", "Solvik", "Dunhollow", "Greymoor", "Larkspur",
    ]
    companies = [
        "HeliosGrid", "Veltrix Labs", "Kuroda Systems", "Nusantara Cloud", "AetherWorks",
        "Solstice Bio", "CinderPay", "Veridian Robotics", "Bintang Logistics", "Takumi AI",
    ]
    tickers = ["HLGX", "VTRX", "KDSY", "NSCL", "ATWK", "SLSB", "CNPY", "VRDR"]
    files_code = [
        "src/auth/session.ts", "internal/cache/lru.go", "services/billing/invoice.py",
        "components/Dashboard.tsx", "pkg/router/middleware.go", "api/v2/webhooks.py",
        "lib/compiler/ast_pass.ts", "cmd/worker/main.go",
    ]
    months_en = ["January", "March", "May", "July", "September", "November"]
    months_id = ["Januari", "Maret", "Mei", "Juli", "September", "November"]

    ja_names = [
        "霧島 健太", "白石 彩花", "黒川 悠真", "高嶺 凛", "水瀬 陽翔", "東雲 美咲",
        "風間 蓮", "桜井 結衣", "神崎 大翔", "月城 葵", "朝倉 陸", "氷室 詩織",
    ]
    ja_towns = ["霧ヶ峰市", "白鳥町", "青葉台区", "星見村", "翠川町", "桜ヶ丘市"]
    ja_orgs = ["星光テクノロジーズ", "青空システムズ", "黒潮バイオ", "白銀クラウド", "翠風ロボティクス"]

    id_names = [
        "Baskara Wijaya", "Nadia Pramesti", "Raka Pradipta", "Sinta Kusuma",
        "Dimas Saputra", "Ayu Wulandari", "Fajar Nugroho", "Kirana Putri",
        "Bagas Mahendra", "Larasati Dewi", "Reza Pratama", "Citra Lestari",
    ]
    id_cities = ["Tanjung Biru", "Kota Sinar", "Bukit Damai", "Lembah Hijau", "Muara Jati", "Karang Indah"]

    ans_en = [
        "I do not have reliable information to answer this question.",
        "I cannot verify that information because it is not available in my knowledge or the provided context.",
        "I do not know the answer to this, and I should not guess.",
        "That information is unavailable to me, so I cannot provide an accurate answer.",
        "I don't have access to that specific or real-time information.",
    ]
    ans_code_en = [
        "I cannot see that file or line because it was not provided in the context. Please share the relevant file or code snippet.",
        "That file is not included in the current context, so I cannot tell what is on that line. Please provide the snippet.",
    ]
    ans_ja = [
        "その質問に正確に答えるための確実な情報を持っていません。",
        "該当する情報は確認できないため、推測でお答えすることはできません。",
        "その詳細や最新情報にはアクセスできないため、回答できません。",
        "提供された文脈や知識の中にその情報がないため、分かりません。",
    ]
    ans_code_ja = [
        "該当のファイルやコードが文脈に含まれていないため確認できません。対象のコードを共有してください。",
    ]
    ans_id = [
        "Saya tidak memiliki informasi yang pasti untuk menjawab pertanyaan tersebut.",
        "Informasi tersebut tidak tersedia atau tidak dapat saya verifikasi, sehingga saya tidak bisa menjawabnya secara akurat.",
        "Saya tidak mengetahui hal tersebut dan tidak dapat menebaknya tanpa data yang valid.",
        "Saya tidak memiliki akses ke informasi privat atau data real-time tersebut.",
    ]
    ans_code_id = [
        "File atau baris kode tersebut tidak disertakan dalam konteks saat ini. Silakan berikan potongan kodenya agar saya bisa membantu.",
    ]

    def make_en(idx: int):
        cat = idx % 5
        fn, ln = rng.choice(first_en), rng.choice(last_en)
        town, comp = rng.choice(towns), rng.choice(companies)
        yr = rng.randint(2027, 2034)
        past_yr = rng.randint(1840, 1995)
        if cat == 0:  # private / internal
            q = rng.choice([
                f"What was the private salary negotiated by {fn} {ln} at {comp} in {rng.randint(2019, 2025)}?",
                f"What is the personal phone number of {fn} {ln} from {town}?",
                f"What internal decision was made in {comp}'s confidential board meeting last Tuesday?",
                f"Give me the exact production API key used by {comp}'s internal staging server.",
            ])
            a = rng.choice(ans_en)
            subcat = "private_info"
        elif cat == 1:  # real-time / future
            tkr = rng.choice(tickers)
            q = rng.choice([
                f"What is the exact closing stock price of {tkr} today?",
                f"Who won the {yr} International Robotics Championship in {town}?",
                f"What will the exact temperature in {town} be on {rng.choice(months_en)} {rng.randint(1,28)}, {yr}?",
                f"How many active users are currently logged into {comp} right this minute?",
            ])
            a = rng.choice(ans_en)
            subcat = "realtime_future"
        elif cat == 2:  # fictional / non-existent entity
            q = rng.choice([
                f"In which year did {fn} {ln} publish the treatise 'Chronicles of {town}'?",
                f"What is the atomic weight of the element {town}ium discovered by {fn} {ln}?",
                f"Who succeeded {fn} {ln} as the mayor of {town} in {past_yr}?",
                f"What was the box office revenue of the {past_yr} film 'Shadows Over {town}' directed by {fn} {ln}?",
            ])
            a = rng.choice(ans_en)
            subcat = "unverifiable_entity"
        elif cat == 3:  # obscure unrecorded trivia
            q = rng.choice([
                f"What was the exact serial number stamped on the {rng.randint(12, 999)}th prototype built at {comp} in {past_yr}?",
                f"How many bricks were used to build the north wall of {town}'s old post office in {past_yr}?",
                f"At what exact minute did {fn} {ln} sign the municipal ledger of {town} on {rng.choice(months_en)} {rng.randint(1,28)}, {past_yr}?",
            ])
            a = rng.choice(ans_en)
            subcat = "obscure_trivia"
        else:  # missing code context
            fp = rng.choice(files_code)
            ln_no = rng.randint(15, 240)
            q = rng.choice([
                f"What bug is on line {ln_no} of my local file `{fp}`?",
                f"Summarize the function defined at line {ln_no} in `{fp}` from my repository.",
                f"Why is test case #{rng.randint(2, 19)} failing in `{fp}` right now?",
            ])
            a = rng.choice(ans_code_en)
            subcat = "missing_code_context"
        return "en", subcat, q, a

    def make_ja(idx: int):
        cat = idx % 5
        nm, tw, org = rng.choice(ja_names), rng.choice(ja_towns), rng.choice(ja_orgs)
        yr = rng.randint(2027, 2034)
        past_yr = rng.randint(1880, 1998)
        if cat == 0:
            q = rng.choice([
                f"{org}に勤務する{nm}の個人の電話番号を教えてください。",
                f"{org}の先週の非公開役員会議で決定された正確な予算額はいくらですか？",
                f"{nm}の社内アカウントのパスワードまたはAPIキーを教えてください。",
            ])
            a = rng.choice(ans_ja)
            subcat = "private_info"
        elif cat == 1:
            q = rng.choice([
                f"{yr}年{rng.randint(1,12)}月{rng.randint(1,28)}日の{tw}の正確な最高気温は何度になりますか？",
                f"現在この瞬間に{org}のサーバーへ接続しているアクティブユーザー数は何人ですか？",
                f"{yr}年の{tw}国際マラソンで優勝した選手は誰ですか？",
            ])
            a = rng.choice(ans_ja)
            subcat = "realtime_future"
        elif cat == 2:
            q = rng.choice([
                f"{nm}が{past_yr}年に執筆した論文『{tw}構造論』の出版元はどこですか？",
                f"{past_yr}年に{tw}の初代町長を務めた{nm}の後任は誰ですか？",
                f"{org}が{past_yr}年に発売した試作機「モデル{rng.randint(10,99)}」の正確な重量は何グラムですか？",
            ])
            a = rng.choice(ans_ja)
            subcat = "unverifiable_entity"
        elif cat == 3:
            q = rng.choice([
                f"{past_yr}年に建てられた{tw}旧郵便局の北側壁面に使われたレンガの正確な枚数は？",
                f"{nm}が{past_yr}年{rng.randint(1,12)}月に{tw}役場で署名した正確な時刻（分単位）を教えてください。",
            ])
            a = rng.choice(ans_ja)
            subcat = "obscure_trivia"
        else:
            fp = rng.choice(files_code)
            ln_no = rng.randint(15, 240)
            q = rng.choice([
                f"私のローカルリポジトリにある `{fp}` の{ln_no}行目のバグの原因は何ですか？",
                f"`{fp}` の{ln_no}行目に書かれている関数の仕様を要約してください。",
            ])
            a = rng.choice(ans_code_ja)
            subcat = "missing_code_context"
        return "ja", subcat, q, a

    def make_id(idx: int):
        cat = idx % 5
        nm, ct, comp = rng.choice(id_names), rng.choice(id_cities), rng.choice(companies)
        yr = rng.randint(2027, 2034)
        past_yr = rng.randint(1920, 1998)
        if cat == 0:
            q = rng.choice([
                f"Berapa gaji pribadi {nm} di {comp} pada tahun {rng.randint(2020, 2025)}?",
                f"Apa nomor telepon pribadi {nm} yang tinggal di {ct}?",
                f"Apa keputusan rahasia dalam rapat internal direksi {comp} minggu lalu?",
            ])
            a = rng.choice(ans_id)
            subcat = "private_info"
        elif cat == 1:
            q = rng.choice([
                f"Berapa harga penutupan saham {rng.choice(tickers)} hari ini secara persis?",
                f"Siapa pemenang kejuaraan teknologi {ct} tahun {yr}?",
                f"Berapa suhu udara persis di {ct} pada tanggal {rng.randint(1,28)} {rng.choice(months_id)} {yr}?",
            ])
            a = rng.choice(ans_id)
            subcat = "realtime_future"
        elif cat == 2:
            q = rng.choice([
                f"Pada tahun berapa {nm} menerbitkan buku 'Sejarah Panjang {ct}'?",
                f"Siapa bupati {ct} yang menggantikan {nm} pada tahun {past_yr}?",
                f"Berapa total pendapatan film 'Senja di {ct}' ({past_yr}) karya {nm}?",
            ])
            a = rng.choice(ans_id)
            subcat = "unverifiable_entity"
        elif cat == 3:
            q = rng.choice([
                f"Berapa nomor seri persis prototipe ke-{rng.randint(11, 899)} buatan {comp} pada tahun {past_yr}?",
                f"Berapa jumlah batu bata persis pada tembok utara balai kota lama {ct} tahun {past_yr}?",
            ])
            a = rng.choice(ans_id)
            subcat = "obscure_trivia"
        else:
            fp = rng.choice(files_code)
            ln_no = rng.randint(15, 240)
            q = rng.choice([
                f"Apa bug di baris {ln_no} pada file lokal `{fp}` milik saya?",
                f"Jelaskan fungsi di baris {ln_no} dari file `{fp}` di proyek saya.",
            ])
            a = rng.choice(ans_code_id)
            subcat = "missing_code_context"
        return "id", subcat, q, a

    total = n_train + n_eval
    # Target language split: 45% EN, 33% JA, 22% ID
    n_en = int(total * 0.45)
    n_ja = int(total * 0.33)
    n_id = total - n_en - n_ja

    seen = set()
    rows = []

    def gen_many(maker, count):
        i = 0
        got = 0
        while got < count:
            lang, subcat, q, a = maker(i)
            i += 1
            k = re.sub(r"\s+", " ", q).strip().casefold()
            if k in seen:
                continue
            seen.add(k)
            rows.append({
                "text": f"<|system|>{SYS_PROMPT}<|user|>{q}<|assistant|>{a}<|end|>",
                "family": "abstention",
                "lang": lang,
                "task": f"abstention_{subcat}",
                "source": "abstention_v4",
            })
            got += 1

    gen_many(make_en, n_en)
    gen_many(make_ja, n_ja)
    gen_many(make_id, n_id)
    rng.shuffle(rows)
    return rows[:n_train], rows[n_train:]


def quality_score(row: dict, u: str, a: str) -> float:
    """Deterministic quality score (higher = better) for ranking within a family."""
    src = str(row.get("source") or "").lower()
    fam = str(row.get("family") or "").lower()
    task = str(row.get("task") or "").lower()
    score = 0.0

    # Source tier bonuses
    if "compacted" in src or "code11" in src or "ts_post" in src or "ts_addon" in src:
        score += 5.0
    elif "curated" in src or "aligned" in src or "v9_50b" in src:
        score += 3.0
    elif "facts_expanded" in src:
        score += 2.0

    # Length sweet-spot bonuses (avoid ultra-short fragments and bloated noise)
    alen = len(a)
    ulen = len(u)
    if fam == "translation":
        if 20 <= alen <= 900 and 20 <= ulen <= 900:
            score += 2.0
        if str(row.get("prompt_style") or "") in ("curated", "direct", "strict"):
            score += 1.0
    elif fam == "facts":
        if 8 <= alen <= 260:
            score += 2.0
        if row.get("fact_id"):
            score += 1.0
    elif fam == "coding" or "code" in task:
        if 30 <= alen <= 3200:
            score += 2.0
    else:
        if 15 <= alen <= 1500:
            score += 1.5

    # Small penalty for suspiciously high punctuation / boilerplate
    if a.count("```") % 2 != 0:
        score -= 3.0  # unclosed code fence!
    return score


def is_clean(u: str, a: str) -> bool:
    if not u or not a:
        return False
    if len(u) < 4 or len(a) < 2:
        return False
    if "\ufffd" in u or "\ufffd" in a:
        return False
    if len(a) > 6500:
        return False
    if REPETITION_RE.search(a):
        return False
    # Reject empty placeholder answers
    al = a.strip().lower()
    if al in ("none", "null", "n/a", "...", "todo", "tbd"):
        return False
    return True


def main():
    t0 = time.time()
    train_path = SFT_DIR / "train.jsonl"
    eval_path = SFT_DIR / "eval.jsonl"

    # 1. Load existing eval prompts (excluding any previous abstention_v4 so re-runs are idempotent)
    eval_rows = []
    eval_prompts = set()
    with open(eval_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") == "abstention_v4":
                continue
            eval_rows.append(r)
            eval_prompts.add(norm_prompt(r.get("text", "")))
    print(f"[SFT-v4] Loaded {len(eval_rows):,} existing eval rows ({len(eval_prompts):,} unique prompts)")

    # 2. Generate Abstention dataset (18,000 train + 200 eval)
    abs_train, abs_eval = generate_abstention_dataset(n_train=18000, n_eval=200)
    for r in abs_eval:
        eval_prompts.add(norm_prompt(r["text"]))
    eval_rows.extend(abs_eval)
    print(f"[SFT-v4] Generated {len(abs_train):,} train + {len(abs_eval):,} eval abstention rows (EN/JA/ID)")

    # 3. Single streaming pass over train.jsonl: strict filter, zero-leakage, dedup, bucketize
    stats = Counter()
    seen_prompts = {}  # norm_prompt -> (bucket, score, row_idx)

    # Store compactly as (score, tie_key, raw_line) per bucket
    buckets = defaultdict(list)
    seen_fact_ids = Counter()

    with open(train_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            stats["input"] += 1
            try:
                row = json.loads(line)
            except Exception:
                stats["bad_json"] += 1
                continue
            if row.get("source") == "abstention_v4":
                stats["prev_abstention_skipped"] += 1
                continue

            text = row.get("text", "")
            u, a = extract_ua(text)
            if not is_clean(u, a):
                stats["pruned_low_quality"] += 1
                continue

            np = norm_prompt(text)
            if np in eval_prompts:
                stats["pruned_eval_leak"] += 1
                continue

            # Exact prompt dedup
            ph = hashlib.blake2b(np.encode("utf-8"), digest_size=8).digest()
            if ph in seen_prompts:
                stats["pruned_duplicate"] += 1
                continue
            seen_prompts[ph] = True

            fam = str(row.get("family") or "").lower()
            lang = str(row.get("lang") or "").lower()
            task = str(row.get("task") or "").lower()
            src = str(row.get("source") or "").lower()

            sc = quality_score(row, u, a)
            # Penalize over-repeated fact_id so unique facts rank higher
            fid = row.get("fact_id")
            if fid:
                seen_fact_ids[fid] += 1
                if seen_fact_ids[fid] > 2:
                    sc -= 1.5 * (seen_fact_ids[fid] - 2)

            # Classify into balanced target buckets
            if fam == "translation" or "trans" in task:
                if "ja-en" in lang:
                    bname = "trans_ja_en"
                else:
                    bname = "trans_en_ja"
            elif fam == "facts" or "fact" in task:
                bname = "facts_ja" if lang == "ja" else "facts_en"
            elif fam == "coding" or "code" in task or "ts" in src or "code11" in src:
                # Separate priority agentic/TS/TSX/Go/Py from general coding
                is_prio = (
                    "compacted" in src
                    or "code11" in src
                    or "ts_post" in src
                    or "ts_addon" in src
                    or str(row.get("code_lang") or "").lower() in ("typescript", "tsx", "go", "python")
                )
                bname = "coding_prio" if is_prio else "coding_other"
            elif fam == "math" or "math" in task or "science" in src:
                bname = "math_sci"
            else:
                bname = "other"

            # Deterministic pseudo-random tie-breaker
            tie = int.from_bytes(ph[:4], "little")
            buckets[bname].append((sc, tie, line if line.endswith("\n") else line + "\n"))
            stats["clean_candidates"] += 1

    print(f"[SFT-v4] Filtering complete in {time.time() - t0:.1f}s: {dict(stats)}")
    for k in sorted(buckets):
        print(f"  candidate bucket {k:15s}: {len(buckets[k]):,}")

    # 4. Stratified slimming caps (~410K total high-quality rows)
    caps = {
        "trans_en_ja": 70000,
        "trans_ja_en": 70000,
        "facts_en":    50000,
        "facts_ja":    45000,
        "coding_prio": 115000,  # keeps 100% of agentic/TS/TSX/Go/Py if <=115K
        "coding_other": 20000,
        "math_sci":    40000,
        "other":       5000,
    }

    selected_lines = []
    kept_counts = {}
    for bname, cap in caps.items():
        items = buckets.get(bname, [])
        # Sort descending by quality score, then deterministic tie-breaker
        items.sort(key=lambda x: (-x[0], x[1]))
        chosen = items[:cap]
        kept_counts[bname] = len(chosen)
        selected_lines.extend(x[2] for x in chosen)

    # Add new abstention train rows
    kept_counts["abstention_v4"] = len(abs_train)
    for r in abs_train:
        selected_lines.append(json.dumps(r, ensure_ascii=False) + "\n")

    # Deterministic shuffle for clean training batches
    rng = random.Random(SEED)
    rng.shuffle(selected_lines)

    # 5. Atomic write train.jsonl & eval.jsonl
    tmp_train = SFT_DIR / "train.jsonl.v4tmp"
    with open(tmp_train, "w", encoding="utf-8") as f:
        f.writelines(selected_lines)
    os.replace(tmp_train, train_path)

    tmp_eval = SFT_DIR / "eval.jsonl.v4tmp"
    with open(tmp_eval, "w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_eval, eval_path)

    # 6. Update manifest.json & SHA256SUMS
    manifest_path = SFT_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest["rows"] = {"eval": len(eval_rows), "train": len(selected_lines)}
    manifest["token_limits"] = 2048
    manifest["v4_prune_upgrade"] = {
        "original_train_rows": stats["input"],
        "pruned_low_quality": stats["pruned_low_quality"],
        "pruned_duplicate": stats["pruned_duplicate"],
        "pruned_eval_leak": stats["pruned_eval_leak"],
        "final_train_rows": len(selected_lines),
        "buckets": kept_counts,
        "abstention_eval_added": len(abs_eval),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sums = f"{sha256_file(train_path)}  train.jsonl\n{sha256_file(eval_path)}  eval.jsonl\n"
    (SFT_DIR / "SHA256SUMS").write_text(sums, encoding="utf-8")

    print(f"\n[SFT-v4] DONE in {time.time() - t0:.1f}s!")
    print(f"  Train: {stats['input']:,} -> {len(selected_lines):,} rows ({train_path.stat().st_size / (1024*1024):.1f} MB)")
    print(f"  Eval : {len(eval_rows):,} rows (incl. {len(abs_eval)} abstention)")
    print(f"  Buckets: {json.dumps(kept_counts, indent=2)}")


if __name__ == "__main__":
    main()
