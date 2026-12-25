"""Build zero-leakage DPO & verifiable RL anchors for Facts (`value_hit`/`attr_ok`/`subj_bind`)
and EN<->JA Translation (`chrF`/`lang_ok`/paragraph-order/anti-QA).

Outputs:
  - data/code11_post/dpo/facts_anchor_train.jsonl      (7,000 new distinct EN+JA fact DPO pairs)
  - data/code11_post/dpo/trans_anchor_train.jsonl      (2,600 new distinct EN<->JA trans DPO pairs)
  - data/code11_post/rl/facts_trans_anchor_train.jsonl (2,000 fact-anchor-v1 + 2,000 trans-anchor-v1)
  - data/code11_post/eval/rl_facts_trans_eval.jsonl    (60 fact-anchor-v1 + 60 trans-anchor-v1 eval)

Invariants enforced:
  1. Zero leakage from facts_holdout_entity.tsv, facts_holdout_property.tsv,
     eval_data/kftt_heldout_enja.jsonl, and all SFT/DPO/RL eval splits.
  2. Every DPO pair is distinct from existing dpo_train_data/train.jsonl prompts.
  3. Every generated RL anchor's gold answer is self-verified by verifier.py (>=0.95)
     before emission so zero broken/noisy labels enter GRPO.
  4. Native bpe_v9.bin bounds strictly respected (<=1024 DPO, <=383 prompt RL for Kaggle T4).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/code11"))
sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))

from corpus import native
from merge_posttrain import prompt as extract_prompt, qhash, valid
from tickets import OUT
from verifier import verify_fact_anchor, verify_trans_anchor

SYS_EN_FACT = "You are a helpful, accurate multilingual assistant."
SYS_JA_FACT = "あなたは多言語AIアシスタントです。親切で正直で正確に回答します。"
SYS_TRANS = "You are a professional translator. Translate accurately and naturally."


def clean(s: str) -> str:
    return (s or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def parse_sft_chat(text: str):
    """Return (system, user, assistant) from `<|system|>...<|user|>...<|assistant|>...<|end|>`."""
    s = clean(text)
    if "<|user|>" not in s or "<|assistant|>" not in s:
        return "", "", ""
    head, rest = s.split("<|user|>", 1)
    sys_txt = head.removeprefix("<|system|>").strip()
    user_txt, ans_txt = rest.rsplit("<|assistant|>", 1)
    ans_txt = ans_txt.removesuffix("<|end|>").strip()
    return sys_txt, user_txt.strip(), ans_txt


def load_blocklists():
    blocked_q = set()
    blocked_fact_ids = set()
    blocked_qids = set()
    blocked_trans = set()
    existing_dpo_q = set()

    # 1. Holdout entity & property TSVs
    for p, is_entity in [
        (ROOT / "data/facts_holdout_entity.tsv", True),
        (ROOT / "data/facts_holdout_property.tsv", False),
    ]:
        if p.exists():
            for line in p.open(encoding="utf-8", errors="replace"):
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 8:
                    cat, qid = parts[0].strip(), parts[7].strip()
                    blocked_fact_ids.add(f"{cat}::{qid}")
                    if is_entity:
                        blocked_qids.add(qid)

    # 2. Eval files & held-out translation/fact benchmarks
    for p in [
        ROOT / "sft_train_data/eval.jsonl",
        ROOT / "dpo_train_data/eval.jsonl",
        ROOT / "rl_train_data/eval.jsonl",
        *(ROOT / "eval_data").glob("*.jsonl"),
        *(ROOT / "data/eval").glob("*.jsonl"),
    ]:
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8", errors="replace"):
            r = json.loads(line)
            if r.get("fact_id"):
                blocked_fact_ids.add(r["fact_id"])
            if "text" in r and "<|user|>" in r["text"]:
                blocked_q.add(qhash(extract_prompt(r)))
            if "prompt" in r and isinstance(r["prompt"], str):
                blocked_q.add(qhash(r["prompt"]))
            if "en" in r and "ja" in r:
                blocked_trans.add(qhash(clean(r["en"])))
                blocked_trans.add(qhash(clean(r["ja"])))
            for k in ("question", "source_text"):
                if isinstance(r.get(k), str):
                    blocked_q.add(qhash(r[k]))

    # 3. Existing DPO train prompts (so newly mined DPO pairs are 100% distinct)
    dpo_tr = ROOT / "dpo_train_data/train.jsonl"
    if dpo_tr.exists():
        for line in dpo_tr.open(encoding="utf-8", errors="replace"):
            r = json.loads(line)
            existing_dpo_q.add(qhash(r["prompt"]))

    return blocked_q, blocked_fact_ids, blocked_qids, blocked_trans, existing_dpo_q


def extract_qid(fact_id: str) -> str:
    return fact_id.split("::", 1)[1] if "::" in (fact_id or "") else ""


def build_fact_anchors(tok_len, blocked_q, blocked_fact_ids, blocked_qids, existing_dpo_q):
    """Build 7,000 distinct Fact DPO pairs + 2,000 verifiable RL fact anchors + 60 RL fact evals."""
    rng = random.Random(20261207)

    # Load clean fact rows from sft_facts_expanded/train.jsonl + sft_mixed_enja/train.jsonl
    by_subj = defaultdict(list)       # (lang, subject_key) -> list of parsed fact dicts
    by_cat = defaultdict(list)        # (lang, category) -> list of parsed fact dicts
    by_fid_lang = {}                  # (fact_id, lang) -> parsed fact dict
    tier1_pool = {"en": [], "ja": []}
    expanded_pool = {"en": [], "ja": []}
    seen_prompt_load = set()

    fact_sources = [
        ROOT / "sft_data/sft_facts_expanded/train.jsonl",
        ROOT / "sft_data/sft_mixed_enja/train.jsonl",
    ]
    for src_path in fact_sources:
        if not src_path.exists():
            continue
        for line in src_path.open(encoding="utf-8", errors="replace"):
            if '"facts"' not in line and '"fact_qa"' not in line:
                continue
            r = json.loads(line)
            if r.get("family") != "facts" and r.get("task") != "fact_qa":
                continue
            lang = str(r.get("lang", "")).lower()
            if lang not in ("en", "ja"):
                continue
            fid = str(r.get("fact_id", ""))
            cat = str(r.get("category", ""))
            if not cat or not fid:
                continue
            if fid in blocked_fact_ids or extract_qid(fid) in blocked_qids:
                continue
            sys_txt, user_txt, ans_txt = parse_sft_chat(r.get("text", ""))
            if not user_txt or not ans_txt:
                continue
            qh = qhash(user_txt)
            if qh in blocked_q or qh in seen_prompt_load:
                continue
            val = clean(r.get("value_en" if lang == "en" else "value_ja", ""))
            subj = clean(r.get("subject_en" if lang == "en" else "subject_ja", ""))
            if not val or not subj:
                continue
            seen_prompt_load.add(qh)
            item = {
                "system": sys_txt or (SYS_JA_FACT if lang == "ja" else SYS_EN_FACT),
                "prompt": user_txt,
                "answer": ans_txt,
                "lang": lang,
                "category": cat,
                "subject": subj,
                "value": val,
                "fact_id": fid,
                "source": str(r.get("source", "facts")),
                "qh": qh,
            }
            by_subj[(lang, subj.lower())].append(item)
            by_cat[(lang, cat)].append(item)
            by_fid_lang[(fid, lang)] = item
            if "tier1" in item["source"]:
                tier1_pool[lang].append(item)
            else:
                expanded_pool[lang].append(item)

    for lang in ("en", "ja"):
        rng.shuffle(tier1_pool[lang])
        rng.shuffle(expanded_pool[lang])

    # --- A. Build 7,000 DISTINCT Fact DPO pairs (3,500 EN + 3,500 JA) ---
    # Target mix: ~50% attr_confusion, ~35% subj_bind_confusion, ~15% lang_or_code_bleed
    dpo_rows = []
    dpo_cnt = Counter()
    used_dpo_q = set(existing_dpo_q)

    for lang in ("en", "ja"):
        target_lang = 3500
        # Prioritize Tier-1 first, then multi-attribute Expanded
        ordered = tier1_pool[lang] + expanded_pool[lang]
        # Prefer subjects with >=2 distinct attributes for attr_confusion
        multi_attr = [it for it in ordered if len({x["category"] for x in by_subj[(lang, it["subject"].lower())]}) >= 2]
        single_attr = [it for it in ordered if len({x["category"] for x in by_subj[(lang, it["subject"].lower())]}) < 2]
        candidates = multi_attr + single_attr

        lang_added = 0
        for idx, it in enumerate(candidates):
            if lang_added >= target_lang:
                break
            if it["qh"] in used_dpo_q:
                continue

            mode_slot = idx % 20
            rejected = None
            obj = None

            # 50% (slots 0..9): Same subject, WRONG attribute
            if mode_slot < 10:
                siblings = [x for x in by_subj[(lang, it["subject"].lower())] if x["category"] != it["category"] and x["answer"] != it["answer"]]
                if siblings:
                    pick = siblings[idx % len(siblings)]
                    rejected = pick["answer"]
                    obj = "fact_attr_confusion"

            # 35% (slots 10..16, or fallback): Same category, WRONG subject's answer
            if rejected is None and mode_slot < 17:
                peers = by_cat[(lang, it["category"])]
                if len(peers) >= 2:
                    for offset in range(1, 6):
                        cand = peers[(idx * 7 + offset) % len(peers)]
                        if cand["subject"].lower() != it["subject"].lower() and cand["value"].lower() != it["value"].lower():
                            rejected = cand["answer"]
                            obj = "fact_subj_bind_confusion"
                            break

            # 15% (slots 17..19, or fallback): Opposite language / coding format bleed
            if rejected is None:
                opp_lang = "ja" if lang == "en" else "en"
                opp = by_fid_lang.get((it["fact_id"], opp_lang))
                if opp and (idx % 3 != 0):
                    rejected = opp["answer"]
                    obj = "fact_lang_bleed"
                else:
                    rejected = json.dumps({"tool": "search", "query": it["subject"]}, ensure_ascii=False)
                    obj = "fact_code_bleed"

            if not rejected or rejected.strip() == it["answer"].strip():
                continue
            prefix = f"<|system|>{it['system']}<|user|>{it['prompt']}<|assistant|>"
            if max(tok_len((prefix + x + "<|end|>").encode()) for x in (it["answer"], rejected)) > 1024:
                continue

            row = dict(
                system=it["system"],
                prompt=it["prompt"],
                chosen=it["answer"],
                rejected=rejected,
                lang=lang,
                task=f"fact_anchor_{obj}",
                objective=obj,
                category=it["category"],
                fact_id=it["fact_id"],
                source=it["source"],
            )
            if valid("dpo", row):
                used_dpo_q.add(it["qh"])
                dpo_rows.append(row)
                dpo_cnt[(lang, obj)] += 1
                lang_added += 1

    # --- B. Build 2,000 Verifiable RL Fact Anchors (1,000 EN + 1,000 JA; 70% Tier-1, 30% Expanded) ---
    rl_fact_rows = []
    rl_cnt = Counter()
    used_rl_q = set()

    for lang in ("en", "ja"):
        # Select 700 Tier-1 + 300 Expanded (all self-verified == 1.0 by verify_fact_anchor!)
        for pool_name, pool, quota in [
            ("tier1", tier1_pool[lang], 700),
            ("expanded", expanded_pool[lang], 300),
        ]:
            added = 0
            # Diversify across categories round-robin
            cat_buckets = defaultdict(list)
            for it in pool:
                cat_buckets[it["category"]].append(it)
            cats = sorted(cat_buckets.keys())
            ptrs = {c: 0 for c in cats}
            progressed = True
            while added < quota and progressed:
                progressed = False
                for c in cats:
                    if added >= quota:
                        break
                    lst = cat_buckets[c]
                    while ptrs[c] < len(lst):
                        it = lst[ptrs[c]]
                        ptrs[c] += 1
                        if it["qh"] in used_rl_q:
                            continue
                        prefix = f"<|system|>{it['system']}<|user|>{it['prompt']}<|assistant|>"
                        if tok_len(prefix.encode()) > 383:
                            continue
                        spec = json.dumps(
                            {
                                "category": it["category"],
                                "lang": lang,
                                "subject": it["subject"],
                                "value": it["value"],
                            },
                            ensure_ascii=False,
                        )
                        # Self-verify gold answer scores >= 0.95!
                        if verify_fact_anchor(it["answer"], it["value"], spec, lang) < 0.95:
                            continue
                        rrow = dict(
                            system=it["system"],
                            prompt=it["prompt"],
                            setup="fact-anchor-v1",
                            tests=spec,
                            expected_output=it["value"],
                            mock_input="",
                            kind="fact_anchor",
                            lang=lang,
                            objective=f"fact_rl_{pool_name}",
                            task=f"fact_rl::{lang}::{it['fact_id']}::{added}",
                            category=it["category"],
                            fact_id=it["fact_id"],
                            source=it["source"],
                        )
                        if valid("rl", rrow):
                            used_rl_q.add(it["qh"])
                            rl_fact_rows.append(rrow)
                            rl_cnt[(lang, pool_name)] += 1
                            added += 1
                            progressed = True
                            break

    # --- C. Build 60 Verifiable RL Fact Eval tasks (30 EN + 30 JA) from sft_train_data/eval.jsonl ---
    rl_fact_eval = []
    ev_cnt = Counter()
    ev_seen = set()
    for line in (ROOT / "sft_train_data/eval.jsonl").open(encoding="utf-8", errors="replace"):
        if ev_cnt["en"] >= 30 and ev_cnt["ja"] >= 30:
            break
        r = json.loads(line)
        if r.get("family") != "facts":
            continue
        lang = str(r.get("lang", "")).lower()
        if lang not in ("en", "ja") or ev_cnt[lang] >= 30:
            continue
        cat = str(r.get("category", ""))
        val = clean(r.get("value_en" if lang == "en" else "value_ja", ""))
        subj = clean(r.get("subject_en" if lang == "en" else "subject_ja", ""))
        if not cat or not val or not subj:
            continue
        sys_txt, user_txt, ans_txt = parse_sft_chat(r.get("text", ""))
        if not user_txt or not ans_txt:
            continue
        qh = qhash(user_txt)
        if qh in ev_seen or qh in used_rl_q:
            continue
        prefix = f"<|system|>{sys_txt}<|user|>{user_txt}<|assistant|>"
        if tok_len(prefix.encode()) > 383:
            continue
        spec = json.dumps({"category": cat, "lang": lang, "subject": subj, "value": val}, ensure_ascii=False)
        if verify_fact_anchor(ans_txt, val, spec, lang) < 0.95:
            continue
        rrow = dict(
            system=sys_txt,
            prompt=user_txt,
            setup="fact-anchor-v1",
            tests=spec,
            expected_output=val,
            mock_input="",
            kind="fact_anchor",
            lang=lang,
            objective="fact_rl_eval",
            task=f"fact_eval::{lang}::{r.get('fact_id', ev_cnt[lang])}",
            category=cat,
            eval_bucket=f"fact_{lang}",
        )
        if valid("rl", rrow):
            ev_seen.add(qh)
            rl_fact_eval.append(rrow)
            ev_cnt[lang] += 1

    print("Fact anchors -> DPO:", len(dpo_rows), dict(dpo_cnt), "| RL train:", len(rl_fact_rows), dict(rl_cnt), "| RL eval:", dict(ev_cnt), flush=True)
    return dpo_rows, rl_fact_rows, rl_fact_eval


def _split_sents(text: str, is_ja: bool) -> list[str]:
    if is_ja:
        parts = re.findall(r"[^。！？]+[。！？]?", text)
    else:
        parts = re.findall(r"[^.!?]+[.!?]?", text)
    return [p.strip() for p in parts if p.strip()]


def build_translation_anchors(tok_len, blocked_q, blocked_trans, existing_dpo_q):
    """Build 2,600 distinct Translation DPO pairs + 2,000 verifiable RL trans anchors + 60 KFTT RL evals."""
    rng = random.Random(20261208)

    pools = {"en-ja": [], "ja-en": []}
    seen_load = set()

    for src_path in [ROOT / "sft_data/sft_translation_curated/train.jsonl", ROOT / "sft_data/sft_v9_50b/v9_sft_hard_train.jsonl"]:
        if not src_path.exists():
            continue
        for line in src_path.open(encoding="utf-8", errors="replace"):
            if '"translation"' not in line:
                continue
            r = json.loads(line)
            if r.get("family") != "translation":
                continue
            lang = str(r.get("lang", "")).lower()
            if lang not in ("en-ja", "ja-en"):
                continue
            sys_txt, user_txt, ans_txt = parse_sft_chat(r.get("text", ""))
            if not user_txt or not ans_txt or len(ans_txt) < 8 or len(ans_txt) > 550:
                continue
            qh = qhash(user_txt)
            if qh in blocked_q or qh in seen_load:
                continue
            # Extract bare source text (strip common instruction prefixes)
            src_bare = re.sub(
                r"^(?:日本語に翻訳[:：]|Translate to English[:：]|Translate to Japanese[:：]|英語に翻訳[:：]|次の文を.*?翻訳してください[:：\n]*)\s*",
                "",
                user_txt,
                flags=re.S,
            ).strip()
            if qhash(src_bare) in blocked_trans or qhash(ans_txt) in blocked_trans:
                continue
            seen_load.add(qh)
            sents = _split_sents(ans_txt, is_ja=(lang == "en-ja"))
            pools[lang].append({
                "system": sys_txt or SYS_TRANS,
                "prompt": user_txt,
                "src": src_bare,
                "ref": ans_txt,
                "lang": lang,
                "multi": len(sents) >= 2,
                "sents": sents,
                "source": str(r.get("source", "translation")),
                "qh": qh,
            })

    for d in ("en-ja", "ja-en"):
        rng.shuffle(pools[d])

    # --- A. Build 2,600 DISTINCT Translation DPO pairs (1,300 EN->JA + 1,300 JA->EN) ---
    dpo_rows = []
    dpo_cnt = Counter()
    used_dpo_q = set(existing_dpo_q)

    for direction in ("en-ja", "ja-en"):
        target_dir = 1300
        # Prioritize multi-sentence paragraphs first so paragraph-order pairs are rich
        ordered = [x for x in pools[direction] if x["multi"]] + [x for x in pools[direction] if not x["multi"]]
        added = 0
        for idx, it in enumerate(ordered):
            if added >= target_dir:
                break
            if it["qh"] in used_dpo_q:
                continue

            slot = idx % 20
            rejected = None
            obj = None

            # 40% (slots 0..7): Paragraph order swap or truncated final sentence
            if slot < 8 and it["multi"] and len(it["sents"]) >= 2:
                sents = it["sents"]
                joiner = "" if direction == "en-ja" else " "
                if slot % 2 == 0:
                    rejected = joiner.join(reversed(sents))
                    obj = "trans_paragraph_order"
                else:
                    rejected = joiner.join(sents[:-1])
                    obj = "trans_truncated_clause"

            # 35% (slots 8..14, or fallback): Anti-QA collapse / chatty meta-wrapper
            if rejected is None and slot < 15:
                if direction == "en-ja":
                    rejected = f"はい、翻訳します：\n{it['ref']}\n以上が翻訳です。"
                else:
                    rejected = f"Sure, here is the English translation:\n{it['ref']}"
                obj = "trans_anti_qa_collapse"

            # 25% (slots 15..19): Untranslated copy or code-fence bleed
            if rejected is None:
                if slot % 2 == 0 and it["src"] and it["src"] != it["ref"]:
                    rejected = it["src"]
                    obj = "trans_untranslated_copy"
                else:
                    rejected = f"```\n{it['ref']}\n```"
                    obj = "trans_code_bleed"

            if not rejected or rejected.strip() == it["ref"].strip():
                continue
            prefix = f"<|system|>{it['system']}<|user|>{it['prompt']}<|assistant|>"
            if max(tok_len((prefix + x + "<|end|>").encode()) for x in (it["ref"], rejected)) > 1024:
                continue

            row = dict(
                system=it["system"],
                prompt=it["prompt"],
                chosen=it["ref"],
                rejected=rejected,
                lang=direction,
                task=f"trans_anchor_{obj}",
                objective=obj,
                source=it["source"],
            )
            if valid("dpo", row):
                used_dpo_q.add(it["qh"])
                dpo_rows.append(row)
                dpo_cnt[(direction, obj)] += 1
                added += 1

    # --- B. Build 2,000 Verifiable RL Translation Anchors (1,000 EN->JA + 1,000 JA->EN) ---
    rl_trans_rows = []
    rl_cnt = Counter()
    used_rl_q = set()

    for direction in ("en-ja", "ja-en"):
        # 40% multi-sentence paragraphs + 60% clean single-sentence KFTT/curated
        multi_p = [x for x in pools[direction] if x["multi"]]
        single_p = [x for x in pools[direction] if not x["multi"]]
        for sub_name, sub_pool, quota in [("para", multi_p, 400), ("sent", single_p, 600)]:
            added = 0
            for it in sub_pool:
                if added >= quota:
                    break
                if it["qh"] in used_rl_q:
                    continue
                prefix = f"<|system|>{it['system']}<|user|>{it['prompt']}<|assistant|>"
                if tok_len(prefix.encode()) > 383:
                    continue
                spec = json.dumps({"dir": direction, "src": it["src"][:350]}, ensure_ascii=False)
                # Self-verify gold translation scores == 1.0!
                if verify_trans_anchor(it["ref"], it["ref"], spec) < 0.99:
                    continue
                rrow = dict(
                    system=it["system"],
                    prompt=it["prompt"],
                    setup="trans-anchor-v1",
                    tests=spec,
                    expected_output=it["ref"],
                    mock_input="",
                    kind="trans_anchor",
                    lang=direction,
                    objective=f"trans_rl_{sub_name}",
                    task=f"trans_rl::{direction}::{sub_name}::{added}",
                    source=it["source"],
                )
                if valid("rl", rrow):
                    used_rl_q.add(it["qh"])
                    rl_trans_rows.append(rrow)
                    rl_cnt[(direction, sub_name)] += 1
                    added += 1

    # --- C. Build 60 Held-Out RL Translation Eval tasks (30 EN->JA + 30 JA->EN) from kftt_heldout_enja.jsonl ---
    rl_trans_eval = []
    ev_cnt = Counter()
    kftt_ev = ROOT / "eval_data/kftt_heldout_enja.jsonl"
    if kftt_ev.exists():
        kftt_lines = [json.loads(l) for l in kftt_ev.open(encoding="utf-8") if l.strip()]
        for idx, item in enumerate(kftt_lines):
            if ev_cnt["en-ja"] >= 30 and ev_cnt["ja-en"] >= 30:
                break
            en, ja = clean(item.get("en", "")), clean(item.get("ja", ""))
            if not en or not ja or len(en) > 380 or len(ja) > 380:
                continue
            direction = "en-ja" if (idx % 2 == 0 and ev_cnt["en-ja"] < 30) else ("ja-en" if ev_cnt["ja-en"] < 30 else "en-ja")
            if ev_cnt[direction] >= 30:
                continue
            if direction == "en-ja":
                user_txt = f"日本語に翻訳: {en}"
                src_s, ref_s = en, ja
            else:
                user_txt = f"Translate to English: {ja}"
                src_s, ref_s = ja, en
            prefix = f"<|system|>{SYS_TRANS}<|user|>{user_txt}<|assistant|>"
            if tok_len(prefix.encode()) > 383:
                continue
            spec = json.dumps({"dir": direction, "src": src_s}, ensure_ascii=False)
            if verify_trans_anchor(ref_s, ref_s, spec) < 0.99:
                continue
            rrow = dict(
                system=SYS_TRANS,
                prompt=user_txt,
                setup="trans-anchor-v1",
                tests=spec,
                expected_output=ref_s,
                mock_input="",
                kind="trans_anchor",
                lang=direction,
                objective="trans_rl_eval",
                task=f"trans_eval::{direction}::{idx}",
                eval_bucket=f"trans_{direction}",
                source="kftt_heldout_enja",
            )
            if valid("rl", rrow):
                rl_trans_eval.append(rrow)
                ev_cnt[direction] += 1

    print("Trans anchors -> DPO:", len(dpo_rows), dict(dpo_cnt), "| RL train:", len(rl_trans_rows), dict(rl_cnt), "| RL eval:", dict(ev_cnt), flush=True)
    return dpo_rows, rl_trans_rows, rl_trans_eval


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    tok_len = native()
    blocked_q, blocked_fact_ids, blocked_qids, blocked_trans, existing_dpo_q = load_blocklists()

    dpo_facts, rl_facts, rl_facts_eval = build_fact_anchors(
        tok_len, blocked_q, blocked_fact_ids, blocked_qids, existing_dpo_q
    )
    dpo_trans, rl_trans, rl_trans_eval = build_translation_anchors(
        tok_len, blocked_q, blocked_trans, existing_dpo_q
    )

    write_jsonl(OUT / "dpo/facts_anchor_train.jsonl", dpo_facts)
    write_jsonl(OUT / "dpo/trans_anchor_train.jsonl", dpo_trans)
    write_jsonl(OUT / "rl/facts_trans_anchor_train.jsonl", rl_facts + rl_trans)
    write_jsonl(OUT / "eval/rl_facts_trans_eval.jsonl", rl_facts_eval + rl_trans_eval)

    print(json.dumps({
        "dpo_facts_anchor": len(dpo_facts),
        "dpo_trans_anchor": len(dpo_trans),
        "rl_facts_anchor": len(rl_facts),
        "rl_trans_anchor": len(rl_trans),
        "rl_facts_trans_eval": len(rl_facts_eval) + len(rl_trans_eval),
    }, indent=2))


if __name__ == "__main__":
    main()
