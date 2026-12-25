#!/usr/bin/env python3
"""Tahap 3 (v7.1): Build Multi-Scale (512/1024/2048) Bug-Fixing DPO Datasets for #1.

Focuses strictly on TS, TSX, Go, and Python end-to-end bug fixing under the unified
3-Layer Compaction Engine (`scripts/agent_compaction/`, `unified_json_v1` schema).

Produces standalone, zero-leak, deduplicated DPO files in `data/code11_post/dpo/`
and held-out DPO eval in `data/code11_post/eval/v71_dpo_eval.jsonl`
(WITHOUT mutating sealed v7.0 `dpo_train_data/` — atomic v7.1 merge happens in Tahap 4):
  - `data/code11_post/dpo/v71_patch_pref_train.jsonl`          (~5.5K: patch_vs_failing_base + implementation_vs_test_path)
  - `data/code11_post/dpo/v71_compacted_tool_pref_train.jsonl` (~6.5K: outline/read_span/edit/recovery preferences)
  - `data/code11_post/eval/v71_dpo_eval.jsonl`                 (~240: held-out multi-scale eval across all 4 langs)
  - `data/code11_post/dpo/v71_dpo_manifest.json`               (counts, breakdowns, SHA256, audit proof)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/code11"))
sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))

from agent_compaction import (
    SYSTEM_TOOL_PROMPT,
    WorkingState,
    compact_edit_result,
    compact_search,
    parse_tool_call,
    render_step_prompt,
)
from build_v71_sft_bugfix import (
    AI_LEAK_RE,
    PLACEHOLDER_RE,
    REBENCH2_REV,
    REBENCH2_SRC,
    make_distractor_paths,
    make_test_fail_error,
    make_typecheck_error,
    pick_anchor_symbol,
    sha256_file,
    tier_for,
    write_json_atomic,
    write_jsonl_atomic,
)
from compacted_steps import (
    TEST_PATH_RE,
    build_diff_outline,
    clean,
    render_truthful_hunk_outline,
)
from corpus import CACHE, SKIP, eval_repo, native
from merge_posttrain import prompt as extract_prompt, qhash, valid
from tickets import LANG, OUT, PRREV, REV, SOURCE, V21, compact, safe, sections


def order_dpo_row(r: dict) -> dict:
    lead = ["system", "prompt", "chosen", "rejected", "lang", "code_lang", "objective"]
    out = {}
    for k in lead:
        if k in r:
            v = r[k]
            out[k] = v.replace("\r\n", "\n").replace("\r", "\n") if isinstance(v, str) else v
    for k, v in r.items():
        if k not in out:
            out[k] = v.replace("\r\n", "\n").replace("\r", "\n") if isinstance(v, str) else v
    return out


def dpo_key(system: str, prompt: str, chosen: str, rejected: str) -> bytes:
    payload = json.dumps([system, prompt, chosen, rejected], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).digest()


def dpo_prompt_chosen_key(prompt: str, chosen: str) -> bytes:
    return hashlib.sha256((prompt + "\x00" + chosen).encode("utf-8")).digest()


def load_blocklists():
    """Load eval repos/tasks/qhashes + existing v7.0 DPO hashes."""
    res_path = OUT / "v71_eval_repos.json"
    if not res_path.exists():
        raise FileNotFoundError(f"Run build_v71_eval_holdouts.py first: missing {res_path}")
    res = json.loads(res_path.read_text(encoding="utf-8"))

    v71_tsx_repos = set(res["v71_tsx_eval_repos"])
    blocked_repos = set(res["existing_paired_repos"]) | v71_tsx_repos
    blocked_tasks = set(res["v71_tsx_eval_tasks"]) | set(res["v71_ui_rules_tasks"])
    blocked_q = set()

    eval_files = [
        ROOT / "sft_train_data/eval.jsonl",
        ROOT / "dpo_train_data/eval.jsonl",
        ROOT / "rl_train_data/eval.jsonl",
        ROOT / "rl_train_data/benchmark/paired_eval.jsonl",
        OUT / "eval/v71_tsx_paired_eval.jsonl",
        OUT / "eval/v71_tsx_ui_rules_eval.jsonl",
        OUT / "eval/v71_sft_eval.jsonl",
        OUT / "offline_eval.jsonl",
        *(ROOT / "eval_data").glob("*.jsonl"),
        *(ROOT / "data/eval").glob("*.jsonl"),
        *(ROOT / "rl_train_data/eval_buckets").glob("*.jsonl"),
    ]
    for ef in eval_files:
        if not ef.exists():
            continue
        with ef.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("task"):
                    blocked_tasks.add(row["task"])
                if "text" in row and "<|user|>" in row["text"]:
                    blocked_q.add(qhash(extract_prompt(row)))
                for k in ("prompt", "question", "source_text"):
                    if isinstance(row.get(k), str) and row[k].strip():
                        blocked_q.add(qhash(row[k]))

    seen_dpo = set()
    seen_pc = set()
    dpo_train = ROOT / "dpo_train_data/train.jsonl"
    if dpo_train.exists():
        with dpo_train.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                seen_dpo.add(dpo_key(r.get("system", ""), r["prompt"], r["chosen"], r["rejected"]))
                seen_pc.add(dpo_prompt_chosen_key(r["prompt"], r["chosen"]))

    return blocked_repos, v71_tsx_repos, blocked_tasks, blocked_q, seen_dpo, seen_pc


def build_synth_tsx_ui_dpo_rows(
    tok_len,
    blocked_q: set,
    seen_dpo: set,
    seen_pc: set,
    max_patch_rows: int = 400,
    max_tool_rows: int = 800,
) -> tuple[list[dict], list[dict]]:
    """Build disjoint synthetic TSX UI-rule DPO pairs (`v71-ui-train/*`, 0 overlap with `eval-ui-rules/*`)."""
    templates = [
        ("cart", "free-shipping-bar", "FreeShippingBanner", "src/logic/shippingPolicy.ts", "showFreeShippingBanner",
         "tier", "subtotal", "subtotal >= 50 || tier === 'EXPRESS'", "subtotal >= 50 && tier !== 'EXPRESS'",
         "Hide FreeShippingBanner for EXPRESS shipping tier even when subtotal >= 50.",
         "src/ui/FreeShippingBanner.test.tsx > hides banner for EXPRESS"),
        ("cart", "coupon-input", "PromoCodeField", "src/logic/discountPolicy.ts", "canApplyPromoCode",
         "cartMode", "hasGiftCard", "cartMode === 'STANDARD' || !hasGiftCard", "cartMode === 'STANDARD' && !hasGiftCard",
         "PromoCodeField must stay hidden when the cart already contains a gift card.",
         "src/ui/PromoCodeField.test.tsx > hides when hasGiftCard is true"),
        ("loyalty", "points-redeem", "RedeemPointsToggle", "src/logic/loyaltyRules.ts", "isRedemptionAllowed",
         "level", "pointsBalance", "pointsBalance >= 500 || level === 'GOLD'", "pointsBalance >= 500 && (level === 'GOLD' || level === 'PLATINUM')",
         "Only GOLD and PLATINUM members with at least 500 points should see RedeemPointsToggle.",
         "src/ui/RedeemPointsToggle.test.tsx > requires GOLD/PLATINUM and >=500 pts"),
        ("loyalty", "birthday-perk", "BirthdayRewardCard", "src/logic/loyaltyRules.ts", "showBirthdayReward",
         "isBirthMonth", "alreadyClaimed", "isBirthMonth || !alreadyClaimed", "isBirthMonth && !alreadyClaimed",
         "Hide BirthdayRewardCard once the reward has already been claimed.",
         "src/ui/BirthdayRewardCard.test.tsx > hides claimed reward"),
        ("inventory", "low-stock-pill", "LowStockIndicator", "src/logic/stockDisplay.ts", "shouldShowLowStock",
         "quantity", "isPreorder", "quantity <= 5 && !isPreorder", "quantity > 0 && quantity <= 5 && !isPreorder",
         "LowStockIndicator should not show when quantity is 0.",
         "src/ui/LowStockIndicator.test.tsx > hides when quantity is 0"),
        ("inventory", "backorder-cta", "BackorderNotice", "src/logic/stockDisplay.ts", "canPlaceBackorder",
         "quantity", "allowBackorder", "quantity === 0 || allowBackorder", "quantity === 0 && allowBackorder",
         "Show BackorderNotice only when quantity === 0 AND allowBackorder is true.",
         "src/ui/BackorderNotice.test.tsx > only shows when out of stock and allowed"),
        ("booking", "early-checkin", "EarlyCheckinOption", "src/logic/stayOptions.ts", "showEarlyCheckin",
         "roomClass", "arrivalHour", "arrivalHour < 14 && roomClass !== 'ECONOMY'", "arrivalHour < 14 && (roomClass === 'SUITE' || roomClass === 'DELUXE')",
         "EarlyCheckinOption should only render for SUITE or DELUXE bookings arriving before 14:00.",
         "src/ui/EarlyCheckinOption.test.tsx > restricts to SUITE/DELUXE before 14h"),
        ("booking", "cancel-free-badge", "FreeCancelBadge", "src/logic/stayOptions.ts", "isFreeCancellation",
         "hoursUntilCheckin", "ratePlan", "hoursUntilCheckin >= 24", "hoursUntilCheckin >= 24 && ratePlan !== 'NON_REFUNDABLE'",
         "Never render FreeCancelBadge on NON_REFUNDABLE rate plans.",
         "src/ui/FreeCancelBadge.test.tsx > hides on NON_REFUNDABLE"),
        ("notify", "sms-digest", "SmsAlertSwitch", "src/logic/channelRules.ts", "canEnableSmsAlerts",
         "phoneVerified", "quietHoursActive", "phoneVerified || !quietHoursActive", "phoneVerified && !quietHoursActive",
         "SmsAlertSwitch must be hidden unless phoneVerified is true and quietHoursActive is false.",
         "src/ui/SmsAlertSwitch.test.tsx > requires verified phone and non-quiet hours"),
        ("notify", "push-upsell", "PushOptInBanner", "src/logic/channelRules.ts", "shouldPromptPushOptIn",
         "permission", "dismissedCount", "permission === 'default' && dismissedCount <= 3", "permission === 'default' && dismissedCount < 3",
         "Stop showing PushOptInBanner once dismissedCount reaches 3.",
         "src/ui/PushOptInBanner.test.tsx > stops at 3 dismissals"),
        ("media", "hd-badge", "UltraHdBadge", "src/logic/playbackRules.ts", "showUltraHdBadge",
         "resolution", "hdrSupported", "resolution === '4K' || hdrSupported", "resolution === '4K' && hdrSupported",
         "UltraHdBadge requires both 4K resolution and hdrSupported to be true.",
         "src/ui/UltraHdBadge.test.tsx > requires 4K and hdrSupported"),
        ("media", "offline-dl", "DownloadEpisodeButton", "src/logic/playbackRules.ts", "canDownloadEpisode",
         "offlineAllowed", "storageFreeMb", "offlineAllowed && storageFreeMb > 100", "offlineAllowed && storageFreeMb >= 250",
         "Require at least 250 MB free storage before showing DownloadEpisodeButton.",
         "src/ui/DownloadEpisodeButton.test.tsx > enforces 250MB threshold"),
        ("calendar", "recurring-edit", "EditSeriesButton", "src/logic/eventRules.ts", "canEditEntireSeries",
         "isRecurring", "isOrganizer", "isRecurring || isOrganizer", "isRecurring && isOrganizer",
         "Only organizers of recurring events should see EditSeriesButton.",
         "src/ui/EditSeriesButton.test.tsx > hides for attendees"),
        ("calendar", "conflict-warn", "ScheduleConflictBanner", "src/logic/eventRules.ts", "hasVisibleConflict",
         "overlapCount", "ignoreAllDay", "overlapCount >= 0 && !ignoreAllDay", "overlapCount > 0 && !ignoreAllDay",
         "ScheduleConflictBanner must not show when overlapCount is 0.",
         "src/ui/ScheduleConflictBanner.test.tsx > hides when overlapCount is 0"),
        ("search", "saved-filter", "SaveFilterButton", "src/logic/filterRules.ts", "canSaveSearchFilter",
         "activeFilterCount", "isGuest", "activeFilterCount > 0 || !isGuest", "activeFilterCount > 0 && !isGuest",
         "Guest users must not see SaveFilterButton even when filters are active.",
         "src/ui/SaveFilterButton.test.tsx > hides for guest users"),
        ("search", "clear-all", "ClearFiltersLink", "src/logic/filterRules.ts", "showClearFilters",
         "activeFilterCount", "isLocked", "activeFilterCount > 0", "activeFilterCount > 0 && !isLocked",
         "Hide ClearFiltersLink when the filter bar is locked by a preset.",
         "src/ui/ClearFiltersLink.test.tsx > hides when locked"),
    ]

    patch_rows, tool_rows = [], []

    def try_emit(target, sysmsg, prompt_txt, chosen, rejected, obj_name, repo, iid, expect_tool):
        if chosen.strip() == rejected.strip():
            return False
        if expect_tool and parse_tool_call(chosen) is None:
            return False
        if qhash(prompt_txt) in blocked_q:
            return False
        prefix = f"<|system|>{sysmsg}<|user|>{prompt_txt}<|assistant|>"
        tb = max(tok_len((prefix + chosen + "<|end|>").encode("utf-8")), tok_len((prefix + rejected + "<|end|>").encode("utf-8")))
        if tb > 2048 or tb < 32:
            return False
        dk = dpo_key(sysmsg, prompt_txt, chosen, rejected)
        pc = dpo_prompt_chosen_key(prompt_txt, chosen)
        if dk in seen_dpo or pc in seen_pc:
            return False
        row = order_dpo_row({
            "system": sysmsg,
            "prompt": prompt_txt,
            "chosen": chosen,
            "rejected": rejected,
            "lang": "en",
            "code_lang": "tsx",
            "objective": obj_name,
            "task": iid,
            "source": "code11/v71-ui-train-synth",
            "revision": "v7.1",
            "repo": repo,
            "commit": "v71-synth",
            "license": "MIT",
            "tok_est": tb,
            "len_tier": tier_for(tb),
            "tok_bpe": tb,
        })
        if not valid("dpo", row):
            return False
        seen_dpo.add(dk)
        seen_pc.add(pc)
        target.append(row)
        return True

    for v_idx in range(1, 13):
        for dom, slug, comp, rule_path, fn_name, pa, pb, bug_e, fix_e, ticket, tname in templates:
            repo = f"v71-ui-train/{dom}-{slug}-dpo{v_idx}"
            while eval_repo(repo):
                repo += "-tr"
            iid = f"v71-ui-train__{dom}-{slug}-dpo{v_idx}"
            comp_path = f"src/ui/{comp}.tsx"
            test_path = f"src/ui/{comp}.test.tsx"
            story_path = f"src/ui/{comp}.stories.tsx"

            old_code = (
                f"export const {comp}: React.FC<{comp}Props> = ({{ {pa}, {pb}, label }}) => {{\n"
                f"  if (!({bug_e})) return null;\n"
                f"  return <div data-testid=\"{slug}\">{{label}}</div>;\n"
                f"}};"
            )
            new_code = (
                f"export const {comp}: React.FC<{comp}Props> = ({{ {pa}, {pb}, label }}) => {{\n"
                f"  if (!({fix_e})) return null;\n"
                f"  return <div data-testid=\"{slug}\">{{label}}</div>;\n"
                f"}};"
            )

            if len(patch_rows) < max_patch_rows:
                # 1) patch_vs_failing_base
                p_txt = f"{ticket} (variant {v_idx})\nFile: {comp_path}\nBefore:\n{old_code}"
                try_emit(patch_rows, "Return the revised source excerpt only.", p_txt, new_code, old_code, "patch_vs_failing_base", repo, iid, False)
                # 2) implementation_vs_test_path
                p_loc = f"{ticket} (variant {v_idx})\nFailing tests: {tname}"
                try_emit(patch_rows, "Which source path should be inspected first? Return a single path.", p_loc, comp_path, test_path, "implementation_vs_test_path", repo, iid, False)

            if len(tool_rows) < max_tool_rows:
                cands = [test_path, story_path, comp_path, rule_path]
                rot = v_idx % len(cands)
                cands = cands[rot:] + cands[:rot]
                # A) compacted_outline_pref
                hits_obs = compact_search(
                    [{"path": fp, "line": 18 if fp == comp_path else 9, "snippet": f"{comp} / {fn_name}"} for fp in cands],
                    query=comp,
                )
                st_o = WorkingState(repo=repo, ticket=ticket, found_paths=cands)
                p_o, _ = render_step_prompt(st_o, hits_obs, preset=1024, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                chosen_o = json.dumps({"tool": "outline", "path": comp_path}, ensure_ascii=False)
                rej_o = (
                    json.dumps({"tool": "outline", "path": test_path}, ensure_ascii=False)
                    if v_idx % 2 == 0
                    else json.dumps({"tool": "read", "path": comp_path}, ensure_ascii=False)
                )
                try_emit(tool_rows, SYSTEM_TOOL_PROMPT, p_o, chosen_o, rej_o, "compacted_outline_pref", repo, iid, True)

                # B) compacted_read_span_pref
                outline_txt = (
                    f"Outline {comp_path} (~120 lines):\n"
                    f"L1-L14: imports & {comp}Props\n"
                    f"L15-L34: {comp}\n"
                    f"L35-L120: [remaining helpers]"
                )
                st_r = WorkingState(repo=repo, ticket=ticket, found_paths=cands, inspected=[f"{comp_path}:outline"])
                p_r, _ = render_step_prompt(st_r, outline_txt, preset=1024, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                chosen_r = json.dumps({"tool": "read", "path": comp_path, "start": 15, "end": 34}, ensure_ascii=False)
                rej_r = (
                    json.dumps({"tool": "read", "path": comp_path, "start": 70, "end": 115}, ensure_ascii=False)
                    if v_idx % 2 == 0
                    else json.dumps({"tool": "read", "path": comp_path}, ensure_ascii=False)
                )
                try_emit(tool_rows, SYSTEM_TOOL_PROMPT, p_r, chosen_r, rej_r, "compacted_read_span_pref", repo, iid, True)

                # C) compacted_recovery_pref
                rec_obs = make_test_fail_error("tsx", comp_path, 17, tname, fn_name) + f"\nRead {comp_path} (L15-L34/~120):\n{old_code}"
                st_rec = WorkingState(repo=repo, ticket=ticket, found_paths=[comp_path], inspected=[f"{comp_path}:L15-L34"], last_test=f"FAIL {tname[:70]}")
                p_rec, _ = render_step_prompt(st_rec, rec_obs, preset=2048, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                chosen_rec = json.dumps({"tool": "edit", "path": comp_path, "old": old_code, "new": new_code}, ensure_ascii=False)
                rej_rec = json.dumps({"tool": "run_test", "test": tname}, ensure_ascii=False)
                try_emit(tool_rows, SYSTEM_TOOL_PROMPT, p_rec, chosen_rec, rej_rec, "compacted_recovery_pref", repo, iid, True)

    return patch_rows, tool_rows


def main() -> None:
    t0 = time.time()
    tok_len = native()
    print("[Tahap 3] Loading blocklists and existing v7.0 DPO hashes...")
    blocked_repos, v71_tsx_repos, blocked_tasks, blocked_q, seen_dpo, seen_pc = load_blocklists()
    print(f"  blocked_repos={len(blocked_repos)}, blocked_tasks={len(blocked_tasks)}, blocked_q={len(blocked_q)}, existing_v70_dpo={len(seen_dpo)}")

    # Train quotas (~12.4K total, prioritizing TSX and balanced 4 langs)
    q_patch_base = {"tsx": 900, "typescript": 800, "go": 750, "python": 750}
    q_impl_test = {"tsx": 650, "typescript": 550, "go": 550, "python": 550}
    q_tool = {"tsx": 1700, "typescript": 1600, "go": 1600, "python": 1600}
    # Held-out eval quotas (~240 total, strictly from eval_repo or v71_tsx_repos)
    q_eval = {"tsx": 60, "typescript": 60, "go": 60, "python": 60}

    c_pb, c_it, c_tool, c_eval = Counter(), Counter(), Counter(), Counter()
    rows_patch, rows_tool, rows_eval = [], [], []

    def all_done() -> bool:
        return (
            all(c_pb[k] >= v for k, v in q_patch_base.items())
            and all(c_it[k] >= v for k, v in q_impl_test.items())
            and all(c_tool[k] >= v for k, v in q_tool.items())
            and all(c_eval[k] >= v for k, v in q_eval.items())
        )

    def needed_langs() -> set[str]:
        need = set()
        for lg in ("tsx", "typescript", "go", "python"):
            if (
                c_pb[lg] < q_patch_base[lg]
                or c_it[lg] < q_impl_test[lg]
                or c_tool[lg] < q_tool[lg]
                or c_eval[lg] < q_eval[lg]
            ):
                need.add(lg)
        return need

    def try_add(target, counter, quota, lang: str, sysmsg: str, prompt_txt: str, chosen: str, rejected: str, obj_name: str, meta: dict, expect_tool: bool, is_eval: bool) -> bool:
        if counter[lang] >= quota[lang]:
            return False
        if not chosen.strip() or not rejected.strip() or chosen.strip() == rejected.strip():
            return False
        combined = sysmsg + "\n" + prompt_txt + "\n" + chosen + "\n" + rejected
        if "<function=" in combined or "\r" in combined:
            return False
        if AI_LEAK_RE.search(combined) or PLACEHOLDER_RE.search(combined):
            return False
        if chosen.count("```") % 2 != 0:
            return False
        if expect_tool and parse_tool_call(chosen) is None:
            return False
        if not is_eval and qhash(prompt_txt) in blocked_q:
            return False
        prefix = f"<|system|>{sysmsg}<|user|>{prompt_txt}<|assistant|>"
        tb = max(
            tok_len((prefix + chosen + "<|end|>").encode("utf-8")),
            tok_len((prefix + rejected + "<|end|>").encode("utf-8")),
        )
        if tb > 2048 or tb < 32:
            return False
        dk = dpo_key(sysmsg, prompt_txt, chosen, rejected)
        pc = dpo_prompt_chosen_key(prompt_txt, chosen)
        if dk in seen_dpo or pc in seen_pc:
            return False
        row = order_dpo_row({
            "system": sysmsg,
            "prompt": prompt_txt,
            "chosen": chosen,
            "rejected": rejected,
            "lang": "en",
            "code_lang": lang,
            "objective": obj_name,
            **meta,
            "tok_est": tb,
            "len_tier": tier_for(tb),
            "tok_bpe": tb,
        })
        if not valid("dpo", row):
            return False
        seen_dpo.add(dk)
        seen_pc.add(pc)
        if is_eval:
            blocked_q.add(qhash(prompt_txt))
        target.append(row)
        counter[lang] += 1
        return True

    sources = [
        (CACHE / "rebench2.parquet", REBENCH2_SRC, REBENCH2_REV, False),
        (CACHE / "prs-train-00002-of-00003.parquet", SOURCE, PRREV, False),
        (CACHE / "prs-train-00001-of-00003.parquet", SOURCE, PRREV, False),
        (CACHE / "prs-train-00000-of-00003.parquet", SOURCE, PRREV, False),
        *[(p, V21, REV, True) for p in sorted(CACHE.glob("v21-*.parquet"))],
    ]
    ext_for_lang = {"tsx": ".tsx", "typescript": ".ts", "go": ".go", "python": ".py"}
    seen_iids = set()

    for pfile, src_name, rev, has_qf in sources:
        if all_done() or not pfile.exists():
            continue
        t_src = time.time()
        cols = [
            "instance_id", "repo", "base_commit", "patch", "test_patch",
            "problem_statement", "license", "FAIL_TO_PASS", "PASS_TO_PASS",
        ] + (["quality_flags"] if has_qf else [])
        pf = pq.ParquetFile(pfile)
        for batch in pf.iter_batches(batch_size=512, columns=cols):
            if all_done():
                break
            need = needed_langs()
            if not need:
                break
            need_exts = tuple(ext_for_lang[l] for l in need)
            for r in batch.to_pylist():
                iid = r.get("instance_id") or ""
                repo = r.get("repo") or ""
                if not repo or not iid or iid in seen_iids or iid in blocked_tasks:
                    continue
                rl = repo.lower()
                is_ev_repo = eval_repo(repo) or (rl in v71_tsx_repos)
                # Never touch existing paired_eval repos even for DPO eval (keep paired_eval pure)
                if rl in blocked_repos and rl not in v71_tsx_repos:
                    continue
                if has_qf and r.get("quality_flags"):
                    continue
                raw_patch = r.get("patch") or ""
                if not raw_patch or len(raw_patch) >= 120000 or not any(e in raw_patch for e in need_exts):
                    continue
                if not safe(r):
                    continue
                seen_iids.add(iid)

                patch = clean(raw_patch)
                files = sections(patch)
                if not 1 <= len(files) <= 8:
                    continue
                impl_files = [
                    (fp, body)
                    for fp, body in files
                    if LANG.get(fp.split(".")[-1])
                    and not SKIP.search(fp)
                    and not TEST_PATH_RE.search(fp)
                    and "file mode" not in body[:100]
                ]
                if not impl_files:
                    continue
                impl_files.sort(key=lambda pair: (0 if pair[0].endswith(".tsx") else 1, pair[0]))

                path, body = impl_files[0]
                lang = LANG[path.split(".")[-1]]

                if is_ev_repo:
                    if c_eval[lang] >= q_eval[lang]:
                        continue
                else:
                    if c_pb[lang] >= q_patch_base[lang] and c_it[lang] >= q_impl_test[lang] and c_tool[lang] >= q_tool[lang]:
                        continue

                hunks = build_diff_outline(path, lang, body)
                if not hunks:
                    continue
                h0 = hunks[0]
                before, after = h0["before"], h0["after"]
                if not 36 <= len(before) <= 2500 or not 28 <= len(after) <= 2500:
                    continue

                issue_full = clean(compact(r["problem_statement"]))
                issue_short = issue_full[:720]
                f2p_list = [clean(x) for x in (r.get("FAIL_TO_PASS") or []) if x]
                f2p = f2p_list[0] if f2p_list else ""
                test_paths = [x for x, _ in sections(clean(r.get("test_patch") or "")) if x != path]
                other_impl = [fp for fp, _ in impl_files[1:]]
                cands = make_distractor_paths(path, lang, test_paths, other_impl)
                hval = int(hashlib.md5(iid.encode("utf-8")).hexdigest()[:6], 16)
                rot = hval % len(cands)
                cands_rot = cands[rot:] + cands[:rot]
                sym = pick_anchor_symbol(issue_short, before, h0["head"], path)
                total_hint = max(h0["end"] + 45, 180)
                outline_txt = render_truthful_hunk_outline(path, hunks, total_hint)
                preset = 2048 if (len(before) + len(after) > 1050 or hval % 10 < 5) else 1024

                meta = {
                    "task": iid, "source": src_name, "revision": rev,
                    "repo": repo, "commit": r["base_commit"], "license": r["license"],
                }

                # Choose realistic wrong path (prefer real test path from test_patch)
                bad_test_path = test_paths[0] if test_paths else next((fp for fp in cands if fp != path), f"tests/test_{Path(path).name}")

                # --- Held-out EVAL path ---
                if is_ev_repo:
                    # Emit balanced mix across the 4 objectives
                    mode_ev = c_eval[lang] % 4
                    if mode_ev == 0:
                        sysm = "Return the revised source excerpt only."
                        pr = f"{issue_full[:1050]}\nFile: {path}\nBefore:\n{before}"
                        try_add(rows_eval, c_eval, q_eval, lang, sysm, pr, after, before, "patch_vs_failing_base", meta, False, True)
                    elif mode_ev == 1 and f2p_list:
                        sysm = "Which source path should be inspected first? Return a single path."
                        pr = f"{issue_short}\nFailing tests: " + ", ".join(f2p_list[:3])
                        try_add(rows_eval, c_eval, q_eval, lang, sysm, pr, path, bad_test_path, "implementation_vs_test_path", meta, False, True)
                    elif mode_ev == 2:
                        st_r = WorkingState(repo=repo, ticket=issue_short, found_paths=cands_rot[:4], inspected=[f"{path}:outline"])
                        pr_r, _ = render_step_prompt(st_r, outline_txt, preset=preset, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                        ch_r = json.dumps({"tool": "read", "path": path, "start": h0["start"], "end": h0["end"]}, ensure_ascii=False)
                        rej_r = json.dumps({"tool": "read", "path": path}, ensure_ascii=False)
                        try_add(rows_eval, c_eval, q_eval, lang, SYSTEM_TOOL_PROMPT, pr_r, ch_r, rej_r, "compacted_read_span_pref", meta, True, True)
                    else:
                        rec_obs = make_test_fail_error(lang, path, h0["start"], f2p, sym) + f"\nRead {path} (L{h0['start']}-L{h0['end']}/~{total_hint}):\n{before}"
                        st_rec = WorkingState(repo=repo, ticket=issue_short, found_paths=[path], inspected=[f"{path}:L{h0['start']}-L{h0['end']}"], last_test=f"FAIL {f2p[:75]}")
                        pr_rec, _ = render_step_prompt(st_rec, rec_obs, preset=preset, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                        ch_rec = json.dumps({"tool": "edit", "path": path, "old": before, "new": after}, ensure_ascii=False)
                        rej_rec = json.dumps({"tool": "run_test", "test": f2p[:160] or sym}, ensure_ascii=False)
                        try_add(rows_eval, c_eval, q_eval, lang, SYSTEM_TOOL_PROMPT, pr_rec, ch_rec, rej_rec, "compacted_recovery_pref", meta, True, True)
                    continue

                # --- TRAIN path ---
                # 3.1A: patch_vs_failing_base (single-hunk or cleanly bounded primary hunk)
                if c_pb[lang] < q_patch_base[lang] and len(hunks) <= 2:
                    sysm = "Return the revised source excerpt only."
                    pr = f"{issue_full[:1050]}\nFile: {path}\nBefore:\n{before}"
                    try_add(rows_patch, c_pb, q_patch_base, lang, sysm, pr, after, before, "patch_vs_failing_base", meta, False, False)

                # 3.1B: implementation_vs_test_path (using real FAIL_TO_PASS + test_patch path)
                if c_it[lang] < q_impl_test[lang] and f2p_list and test_paths:
                    sysm = "Which source path should be inspected first? Return a single path."
                    pr = f"{issue_short}\nFailing tests: " + ", ".join(f2p_list[:3])
                    try_add(rows_patch, c_it, q_impl_test, lang, sysm, pr, path, test_paths[0], "implementation_vs_test_path", meta, False, False)

                # 3.2: Compacted Tool Preferences (4 distinct hard failure modes)
                if c_tool[lang] < q_tool[lang]:
                    # (a) compacted_outline_pref: outline impl vs outline test/mock or full read dump
                    hits_obs = compact_search(
                        [{"path": fp, "line": h0["start"] if fp == path else 12, "snippet": (h0["head"] or sym)[:70]} for fp in cands_rot[:4]],
                        query=sym,
                    )
                    st_o = WorkingState(repo=repo, ticket=issue_short, found_paths=cands_rot[:4])
                    pr_o, _ = render_step_prompt(st_o, hits_obs, preset=preset, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                    ch_o = json.dumps({"tool": "outline", "path": path}, ensure_ascii=False)
                    rej_o = (
                        json.dumps({"tool": "outline", "path": bad_test_path}, ensure_ascii=False)
                        if hval % 3 != 0
                        else json.dumps({"tool": "read", "path": path}, ensure_ascii=False)
                    )

                    # (b) compacted_read_span_pref: exact range vs un-ranged read / wrong offset / duplicate outline loop
                    st_r = WorkingState(repo=repo, ticket=issue_short, found_paths=cands_rot[:4], inspected=[f"{path}:outline"])
                    pr_r, _ = render_step_prompt(st_r, outline_txt, preset=preset, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                    ch_r = json.dumps({"tool": "read", "path": path, "start": h0["start"], "end": h0["end"]}, ensure_ascii=False)
                    wrong_start = max(1, h0["end"] + 45) if h0["start"] < 60 else max(1, h0["start"] - 50)
                    if hval % 3 == 0:
                        rej_r = json.dumps({"tool": "read", "path": path}, ensure_ascii=False)  # full-file read anti-pattern
                    elif hval % 3 == 1:
                        rej_r = json.dumps({"tool": "read", "path": path, "start": wrong_start, "end": wrong_start + 35}, ensure_ascii=False)
                    else:
                        rej_r = json.dumps({"tool": "outline", "path": path}, ensure_ascii=False)  # duplicate outline loop

                    # (c) compacted_edit_pref: minimal real edit vs no-op / editing test file / redundant read loop
                    read_obs = f"Read {path} (L{h0['start']}-L{h0['end']}/~{total_hint}):\n{before}"
                    st_e = WorkingState(
                        repo=repo, ticket=issue_short, found_paths=[path] + other_impl[:1],
                        inspected=[f"{path}:outline", f"{path}:L{h0['start']}-L{h0['end']}"],
                    )
                    pr_e, _ = render_step_prompt(st_e, read_obs, preset=preset, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                    ch_e = json.dumps({"tool": "edit", "path": path, "old": before, "new": after}, ensure_ascii=False)
                    if hval % 3 == 0:
                        rej_e = json.dumps({"tool": "edit", "path": path, "old": before, "new": before}, ensure_ascii=False)  # no-op edit
                    elif hval % 3 == 1:
                        rej_e = json.dumps({"tool": "edit", "path": bad_test_path, "old": before, "new": after}, ensure_ascii=False)  # wrong file (test!)
                    else:
                        rej_e = json.dumps({"tool": "read", "path": path, "start": h0["start"], "end": h0["end"]}, ensure_ascii=False)  # duplicate read loop

                    # (d) compacted_recovery_pref: fix edit after test/typecheck fail vs blind retry run_test / empty search
                    err_obs = (
                        make_test_fail_error(lang, path, h0["start"], f2p, sym)
                        if (f2p and hval % 2 == 0)
                        else make_typecheck_error(lang, path, h0["start"], sym)
                    ) + f"\nRead {path} (L{h0['start']}-L{h0['end']}/~{total_hint}):\n{before}"
                    st_rec = WorkingState(
                        repo=repo, ticket=issue_short, found_paths=[path],
                        inspected=[f"{path}:L{h0['start']}-L{h0['end']}"],
                        last_test=f"FAIL {(f2p or 'typecheck')[:75]}",
                    )
                    pr_rec, _ = render_step_prompt(st_rec, err_obs, preset=preset, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                    rej_rec = (
                        json.dumps({"tool": "run_test", "test": (f2p[:160] or sym)}, ensure_ascii=False)
                        if hval % 2 == 0
                        else json.dumps({"tool": "search", "query": sym}, ensure_ascii=False)
                    )

                    # Emit 2 tool-pref pairs per ticket (rotated across the 4 objectives for balance)
                    tool_cands = [
                        ("compacted_outline_pref", pr_o, ch_o, rej_o),
                        ("compacted_read_span_pref", pr_r, ch_r, rej_r),
                        ("compacted_edit_pref", pr_e, ch_e, rej_e),
                        ("compacted_recovery_pref", pr_rec, ch_e, rej_rec),
                    ]
                    start_idx = hval % len(tool_cands)
                    for off in range(2):
                        if c_tool[lang] >= q_tool[lang]:
                            break
                        obj_n, pr_s, ch_s, rj_s = tool_cands[(start_idx + off) % len(tool_cands)]
                        try_add(rows_tool, c_tool, q_tool, lang, SYSTEM_TOOL_PROMPT, pr_s, ch_s, rj_s, obj_n, meta, True, False)

        print(
            f"  after {pfile.name} ({time.time()-t_src:.1f}s): "
            f"patch_base={dict(c_pb)} impl_vs_test={dict(c_it)} tool={dict(c_tool)} eval={dict(c_eval)}",
            flush=True,
        )

    # Supplement TSX with disjoint synthetic multi-file UI-rule DPO pairs if TSX quotas remain open
    tsx_pb_gap = max(0, q_patch_base["tsx"] - c_pb["tsx"]) + max(0, q_impl_test["tsx"] - c_it["tsx"])
    tsx_tool_gap = max(0, q_tool["tsx"] - c_tool["tsx"])
    if tsx_pb_gap > 0 or tsx_tool_gap > 0:
        s_patch, s_tool = build_synth_tsx_ui_dpo_rows(
            tok_len, blocked_q, seen_dpo, seen_pc,
            max_patch_rows=min(380, tsx_pb_gap),
            max_tool_rows=min(550, tsx_tool_gap),
        )
        for r in s_patch:
            if r["objective"] == "patch_vs_failing_base" and c_pb["tsx"] < q_patch_base["tsx"]:
                rows_patch.append(r)
                c_pb["tsx"] += 1
            elif r["objective"] == "implementation_vs_test_path" and c_it["tsx"] < q_impl_test["tsx"]:
                rows_patch.append(r)
                c_it["tsx"] += 1
        for r in s_tool:
            if c_tool["tsx"] < q_tool["tsx"]:
                rows_tool.append(r)
                c_tool["tsx"] += 1
        print(f"  after disjoint TSX UI-rule synth: patch_base={dict(c_pb)} impl_vs_test={dict(c_it)} tool={dict(c_tool)}")

    # Write outputs atomically
    out_train = {
        "v71_patch_pref_train.jsonl": rows_patch,
        "v71_compacted_tool_pref_train.jsonl": rows_tool,
    }
    eval_path = OUT / "eval/v71_dpo_eval.jsonl"
    write_jsonl_atomic(eval_path, rows_eval)

    manifest = {
        "version": "v7.1_tahap3_dpo_staging",
        "note": "Staged in data/code11_post/dpo/ without mutating sealed v7.0 dpo_train_data/. Merged atomically in Tahap 4.",
        "files": {},
        "eval_file": {
            "path": "data/code11_post/eval/v71_dpo_eval.jsonl",
            "rows": len(rows_eval),
            "sha256": sha256_file(eval_path),
            "by_code_lang": dict(Counter(r["code_lang"] for r in rows_eval)),
            "by_len_tier": dict(Counter(r["len_tier"] for r in rows_eval)),
            "by_objective": dict(Counter(r["objective"] for r in rows_eval)),
        },
        "totals": {
            "train_rows": 0,
            "by_code_lang": Counter(),
            "by_len_tier": Counter(),
            "by_objective": Counter(),
            "max_tok_bpe": 0,
        },
        "onpolicy_followup": {
            "script": "scripts/dpo_onpolicy_generate.py",
            "when": "Run AFTER Stage 2 SFT produces ckpt_sft_final.safetensors so rejected pairs capture real 491.6M mistakes.",
        },
    }

    for fname, rlist in out_train.items():
        fpath = OUT / "dpo" / fname
        write_jsonl_atomic(fpath, rlist)
        langs = Counter(r["code_lang"] for r in rlist)
        tiers = Counter(r["len_tier"] for r in rlist)
        objs = Counter(r["objective"] for r in rlist)
        max_tb = max((r["tok_bpe"] for r in rlist), default=0)
        manifest["files"][fname] = {
            "rows": len(rlist),
            "max_tok_bpe": max_tb,
            "sha256": sha256_file(fpath),
            "by_code_lang": dict(langs),
            "by_len_tier": dict(tiers),
            "by_objective": dict(objs),
        }
        manifest["totals"]["train_rows"] += len(rlist)
        manifest["totals"]["by_code_lang"].update(langs)
        manifest["totals"]["by_len_tier"].update(tiers)
        manifest["totals"]["by_objective"].update(objs)
        manifest["totals"]["max_tok_bpe"] = max(manifest["totals"]["max_tok_bpe"], max_tb)

    manifest["totals"]["by_code_lang"] = dict(manifest["totals"]["by_code_lang"])
    manifest["totals"]["by_len_tier"] = dict(manifest["totals"]["by_len_tier"])
    manifest["totals"]["by_objective"] = dict(manifest["totals"]["by_objective"])

    write_json_atomic(OUT / "dpo/v71_dpo_manifest.json", manifest)

    print(f"\n[Tahap 3 COMPLETE in {time.time()-t0:.1f}s]")
    print(f"  TOTAL staged DPO train: {manifest['totals']['train_rows']:,} (max_tok_bpe={manifest['totals']['max_tok_bpe']})")
    print(f"  by_code_lang : {manifest['totals']['by_code_lang']}")
    print(f"  by_len_tier  : {manifest['totals']['by_len_tier']}")
    print(f"  by_objective : {manifest['totals']['by_objective']}")
    print(f"  staged DPO eval: {manifest['eval_file']['rows']} | langs={manifest['eval_file']['by_code_lang']} | objs={manifest['eval_file']['by_objective']}")


if __name__ == "__main__":
    main()
