#!/usr/bin/env python3
"""Tahap 4.1 + 4.2 (v7.1): Build Multi-Scale (512/1024/2048) Bug-Fixing RL Datasets for #1.

Focuses strictly on TS, TSX, Go, and Python end-to-end bug fixing under the unified
3-Layer Compaction Engine (`scripts/agent_compaction/`, `unified_json_v1` schema) and
existing zero-Docker + Docker verifiers (`scripts/typescript_addon/verifier.py`,
`scripts/code11/repo_reward.py`).

Stages all artifacts under `data/code11_post/` WITHOUT mutating sealed v7.0 `rl_train_data/`
(atomic v7.1 merge + seal runs in `scripts/code11/seal_v71_code_bugfix.py`):
  - `data/code11_post/rl/v71_tool_rl_train.jsonl`      (~3,200: Tier A `code11-tool-v1` zero-Docker)
  - `data/code11_post/rl/v71_localize_rl_train.jsonl`  (~2,200: Tier A `code11-path-v1` zero-Docker)
  - `data/code11_post/rl/v71_repo_rl_train.jsonl`      (~1,400: Tier B `code11-repo-v1` `@sha256:` pinned Docker)
  - `data/code11_post/harness_v71/tasks/<iid>.json`    (immutable Docker task specs for every Tier B train+eval row)
  - `data/code11_post/harness_v71/graders/<p>.py`      (verified grader scripts from SWE-rebench-V2)
  - `data/code11_post/eval/v71_rl_eval.jsonl`          (~200: held-out multi-scale RL eval across all 4 langs)
  - `data/code11_post/rl/v71_rl_manifest.json`         (counts, breakdowns, SHA256, audit proof)
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import sys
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
from merge_posttrain import fields as rl_fields, h as blake_h, prompt as extract_prompt, qhash, valid
from tickets import LANG, MARK, OUT, PRREV, REV, SOURCE, V21, compact, safe, sections
from verifier import verify_tool_call

import harbor_tasks.task_files as hf

IMAGE_PIN_RE = re.compile(r"docker\.io/swerebenchv2/[a-z0-9.\-]+:[^\s@]+@sha256:[a-f0-9]{64}")
TASK_ID_RE = re.compile(r"[\w.\-]+__[\w.\-]+-\d+")


def rl_tier_for(prompt_toks: int) -> str:
    """Exact RL prompt len_tier thresholds from posttrain_v5_zero_defect_seal.py."""
    if prompt_toks <= 352:
        return "512"
    if prompt_toks <= 896:
        return "1024"
    return "2048"


def order_rl_row(r: dict) -> dict:
    lead = [
        "system", "prompt", "setup", "tests", "expected_output", "mock_input",
        "kind", "lang", "code_lang", "objective",
    ]
    out = {}
    for k in lead:
        if k in r:
            v = r[k]
            out[k] = v.replace("\r\n", "\n").replace("\r", "\n") if isinstance(v, str) else v
    for k, v in r.items():
        if k not in out:
            out[k] = v.replace("\r\n", "\n").replace("\r", "\n") if isinstance(v, str) else v
    return out


def load_blocklists():
    res_path = OUT / "v71_eval_repos.json"
    if not res_path.exists():
        raise FileNotFoundError(f"Run build_v71_eval_holdouts.py first: missing {res_path}")
    res = json.loads(res_path.read_text(encoding="utf-8"))

    v71_tsx_repos = set(res["v71_tsx_eval_repos"])
    existing_paired_repos = set(res["existing_paired_repos"])
    blocked_repos = existing_paired_repos | v71_tsx_repos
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
        OUT / "eval/v71_dpo_eval.jsonl",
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

    # Existing RL train/eval keys, prompt hashes, and Docker task IDs
    seen_rl_keys = set()
    seen_rl_q = set()
    used_docker_iids = set()
    for p in (ROOT / "rl_train_data/train.jsonl", ROOT / "rl_train_data/eval.jsonl"):
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                seen_rl_keys.add(blake_h(*rl_fields("rl", r)))
                seen_rl_q.add(qhash(r["prompt"]))
                if r.get("setup") == MARK:
                    if r.get("task"):
                        used_docker_iids.add(r["task"])
                    if r.get("tests"):
                        used_docker_iids.add(str(r["tests"]))

    hdir = ROOT / "rl_train_data/harness/tasks"
    if hdir.exists():
        for tf in hdir.glob("*.json"):
            used_docker_iids.add(tf.stem)

    # Also collect all train prompt hashes (v7.0 + v7.1 staged SFT/DPO) so new v71_rl_eval NEVER collides with train!
    train_q = set(seen_rl_q)
    for p in [
        ROOT / "sft_train_data/train.jsonl",
        ROOT / "dpo_train_data/train.jsonl",
        *(OUT / "sft").glob("v71_*.jsonl"),
        *(OUT / "dpo").glob("v71_*.jsonl"),
    ]:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                train_q.add(qhash(extract_prompt(r)))

    return (
        blocked_repos,
        existing_paired_repos,
        v71_tsx_repos,
        blocked_tasks,
        blocked_q,
        seen_rl_keys,
        seen_rl_q,
        used_docker_iids,
        train_q,
    )


def build_synth_tsx_ui_rl_rows(
    tok_len,
    blocked_q: set,
    seen_rl_keys: set,
    seen_rl_q: set,
    max_tool_rows: int = 320,
    max_loc_rows: int = 240,
) -> tuple[list[dict], list[dict]]:
    """Disjoint synthetic TSX UI-rule Tier A RL tasks (`v71-ui-train/*`, 0 overlap with `eval-ui-rules/*`)."""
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

    tool_rows, loc_rows = [], []

    def try_emit(target, row_dict):
        qh = qhash(row_dict["prompt"])
        if qh in blocked_q or qh in seen_rl_q:
            return False
        rk = blake_h(*rl_fields("rl", row_dict))
        if rk in seen_rl_keys:
            return False
        prefix = f"<|system|>{row_dict['system']}<|user|>{row_dict['prompt']}<|assistant|>"
        lp = tok_len(prefix.encode("utf-8"))
        if lp > 1536 or lp < 16:
            return False
        if row_dict["setup"] == "code11-tool-v1":
            if parse_tool_call(row_dict["expected_output"]) is None:
                return False
            if verify_tool_call(row_dict["expected_output"], row_dict["expected_output"]) != 1:
                return False
        row_dict["tok_est"] = lp
        row_dict["len_tier"] = rl_tier_for(lp)
        row_dict["tok_bpe"] = lp
        row = order_rl_row(row_dict)
        if not valid("rl", row):
            return False
        seen_rl_keys.add(rk)
        seen_rl_q.add(qh)
        target.append(row)
        return True

    for v_idx in range(1, 16):
        for dom, slug, comp, rule_path, fn_name, pa, pb, bug_e, fix_e, ticket, tname in templates:
            repo = f"v71-ui-train/{dom}-{slug}-rl{v_idx}"
            while eval_repo(repo):
                repo += "-tr"
            iid = f"v71-ui-train__{dom}-{slug}-rl{v_idx}"
            comp_path = f"src/ui/{comp}.tsx"
            test_path = f"src/ui/{comp}.test.tsx"
            story_path = f"src/ui/{comp}.stories.tsx"
            cands = [test_path, story_path, comp_path, rule_path]
            rot = v_idx % len(cands)
            cands = cands[rot:] + cands[:rot]

            meta = {
                "task": iid, "source": "code11/v71-ui-train-synth", "revision": "v7.1",
                "repo": repo, "commit": "v71-synth", "license": "MIT",
            }

            if len(loc_rows) < max_loc_rows:
                p_loc = (
                    f"Repository: `{repo}` (TSX)\n"
                    f"Candidate files:\n" + "\n".join(f"- {fp}" for fp in cands) + "\n\n"
                    f"Issue (case {v_idx}): {ticket}\nFailing test: {tname}\n"
                    f"Return only the single repository-relative implementation file path to inspect first."
                )
                try_emit(loc_rows, {
                    "system": "Identify the implementation file most likely to need the fix. Return one repository-relative path and no prose.",
                    "prompt": p_loc, "setup": "code11-path-v1", "tests": "", "expected_output": comp_path,
                    "mock_input": "", "kind": "repo_path", "lang": "en", "code_lang": "tsx",
                    "objective": "localize_from_failure", **meta,
                })

            if len(tool_rows) < max_tool_rows:
                if v_idx % 2 == 1:
                    hits_obs = compact_search(
                        [{"path": fp, "line": 18 if fp == comp_path else 9, "snippet": f"{comp} / {fn_name}"} for fp in cands],
                        query=comp,
                    )
                    st = WorkingState(repo=repo, ticket=f"{ticket} (case {v_idx})", found_paths=cands)
                    pr_t, _ = render_step_prompt(st, hits_obs, preset=1024, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                    exp_t = json.dumps({"tool": "outline", "path": comp_path}, ensure_ascii=False)
                    obj_t = "compacted_outline"
                else:
                    outline_txt = (
                        f"Outline {comp_path} (~120 lines):\n"
                        f"L1-L14: imports & {comp}Props\n"
                        f"L15-L34: {comp}\n"
                        f"L35-L120: [remaining helpers]"
                    )
                    st = WorkingState(repo=repo, ticket=f"{ticket} (case {v_idx})", found_paths=cands, inspected=[f"{comp_path}:outline"])
                    pr_t, _ = render_step_prompt(st, outline_txt, preset=1024, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                    exp_t = json.dumps({"tool": "read", "path": comp_path, "start": 15, "end": 34}, ensure_ascii=False)
                    obj_t = "compacted_read_span"
                try_emit(tool_rows, {
                    "system": SYSTEM_TOOL_PROMPT, "prompt": pr_t, "setup": "code11-tool-v1", "tests": "",
                    "expected_output": exp_t, "mock_input": "", "kind": "tool_call", "lang": "en",
                    "code_lang": "tsx", "objective": obj_t, **meta,
                })

    return tool_rows, loc_rows


def main() -> None:
    t0 = time.time()
    tok_len = native()
    hf.grader_source = functools.lru_cache(None)(hf.grader_source)

    print("[Tahap 4.1+4.2] Loading blocklists, existing RL hashes, and cross-stage train prompt hashes...")
    (
        blocked_repos,
        existing_paired_repos,
        v71_tsx_repos,
        blocked_tasks,
        blocked_q,
        seen_rl_keys,
        seen_rl_q,
        used_docker_iids,
        train_q,
    ) = load_blocklists()
    print(
        f"  blocked_repos={len(blocked_repos)}, blocked_tasks={len(blocked_tasks)}, "
        f"blocked_q={len(blocked_q)}, existing_rl={len(seen_rl_keys)}, used_docker_iids={len(used_docker_iids)}"
    )

    harness_root = OUT / "harness_v71"
    (harness_root / "tasks").mkdir(parents=True, exist_ok=True)
    (harness_root / "graders").mkdir(parents=True, exist_ok=True)

    # Quotas (multi-scale 512/1024/2048 up to prompt <= 1536 BPE tokens)
    q_tool = {"tsx": 900, "typescript": 800, "go": 750, "python": 750}         # 3,200 Tier A tool_call
    q_loc = {"tsx": 650, "typescript": 550, "go": 500, "python": 500}          # 2,200 Tier A localize
    q_repo = {"tsx": 75, "typescript": 450, "go": 450, "python": 450}          # ~1,425 Tier B Docker (@sha256: pinned!)
    q_eval = {"tsx": 50, "typescript": 50, "go": 50, "python": 50}             # 200 held-out eval

    c_tool, c_loc, c_repo, c_eval = Counter(), Counter(), Counter(), Counter()
    rows_tool, rows_loc, rows_repo, rows_eval = [], [], [], []
    written_tasks = 0

    def try_add_rl(target, counter, quota, lang: str, row_dict: dict, is_eval: bool) -> bool:
        if counter[lang] >= quota[lang]:
            return False
        combined = (
            row_dict.get("system", "") + "\n" + row_dict.get("prompt", "") + "\n"
            + row_dict.get("expected_output", "")
        )
        if "<function=" in combined or "\r" in combined:
            return False
        if AI_LEAK_RE.search(combined) or PLACEHOLDER_RE.search(combined):
            return False
        qh = qhash(row_dict["prompt"])
        if is_eval:
            if qh in train_q or qh in blocked_q:
                return False
        else:
            if qh in blocked_q or qh in seen_rl_q:
                return False
        rk = blake_h(*rl_fields("rl", row_dict))
        if rk in seen_rl_keys:
            return False

        prefix = f"<|system|>{row_dict['system']}<|user|>{row_dict['prompt']}<|assistant|>"
        lp = tok_len(prefix.encode("utf-8"))
        if lp > 1536 or lp < 16:
            return False

        if row_dict["setup"] == "code11-tool-v1":
            exp = row_dict["expected_output"]
            if parse_tool_call(exp) is None or verify_tool_call(exp, exp) != 1:
                return False
        elif row_dict["setup"] == "code11-path-v1":
            exp = row_dict["expected_output"].strip()
            if not exp or exp.startswith("/") or ".." in Path(exp).parts or TEST_PATH_RE.search(exp):
                return False

        row_dict["tok_est"] = lp
        row_dict["len_tier"] = rl_tier_for(lp)
        row_dict["tok_bpe"] = lp
        row = order_rl_row(row_dict)
        if not valid("rl", row):
            return False

        seen_rl_keys.add(rk)
        seen_rl_q.add(qh)
        if is_eval:
            blocked_q.add(qh)
        else:
            train_q.add(qh)
        target.append(row)
        counter[lang] += 1
        return True

    # =========================================================================
    # PHASE 1: Tier B Immutable @sha256:-Pinned Docker RL from v21-*.parquet
    # (repo_patch + repo_residual, multi-scale prompt <= 1536, answer <= 512)
    # =========================================================================
    print("[Phase 1] Extracting Tier B @sha256:-pinned Docker RL from v21-*.parquet...")
    t_p1 = time.time()
    v21_cols = [
        "instance_id", "repo", "base_commit", "patch", "test_patch", "problem_statement",
        "license", "FAIL_TO_PASS", "PASS_TO_PASS", "quality_flags", "image_name",
        "env", "workdir", "test_env", "test_files", "install_config", "language",
    ]
    for pfile in sorted(CACHE.glob("v21-*.parquet")):
        if all(c_repo[k] >= v for k, v in q_repo.items()) and all(c_eval[k] >= 12 for k in q_eval):
            break
        pf = pq.ParquetFile(pfile)
        for batch in pf.iter_batches(batch_size=64, columns=v21_cols):
            for r in batch.to_pylist():
                iid = r.get("instance_id") or ""
                repo = r.get("repo") or ""
                if not iid or not repo or iid in used_docker_iids or iid in blocked_tasks:
                    continue
                if r.get("quality_flags") or not TASK_ID_RE.fullmatch(iid):
                    continue
                img = r.get("image_name") or ""
                if not IMAGE_PIN_RE.fullmatch(img):
                    continue
                rl = repo.lower()
                if rl in existing_paired_repos:
                    continue
                is_ev = eval_repo(repo) or (rl in v71_tsx_repos)
                if not safe(r):
                    continue

                raw_patch = clean(r.get("patch") or "")
                files = sections(raw_patch)
                paths = [p for p, _ in files]
                if not paths or len(paths) > 5 or any(Path(p).is_absolute() or ".." in Path(p).parts for p in paths):
                    continue
                if any(SKIP.search(p) for p in paths):
                    continue
                langs_found = {LANG.get(p.split(".")[-1]) for p in paths}
                langs_found.discard(None)
                if not langs_found or (len(langs_found) > 1 and not langs_found <= {"tsx", "typescript"}):
                    continue
                lang = "tsx" if "tsx" in langs_found else sorted(langs_found)[0]

                if is_ev:
                    if c_eval[lang] >= 15:  # reserve up to 15 Docker eval rows per lang (rest Tier A)
                        continue
                else:
                    if c_repo[lang] >= q_repo[lang]:
                        continue

                # Try repo_patch first when patch is compact (<= 512 BPE tokens, <= 3 files)
                emitted = False
                parser = (r.get("install_config") or {}).get("log_parser") or ""
                if not re.fullmatch(r"\w+", parser):
                    continue
                issue = clean(compact(r["problem_statement"]))
                meta = {
                    "task": iid, "source": V21, "revision": REV,
                    "repo": repo, "commit": r["base_commit"], "license": r["license"],
                    "label_evidence": "upstream fail-to-pass and pass-to-pass",
                }

                if len(paths) <= 3 and tok_len(raw_patch.encode("utf-8")) <= 512:
                    sysm = "Return a unified git diff fixing the issue in the checkout. No prose."
                    pr = f"Repository: {repo}\nIssue: {issue}"
                    row_d = {
                        "system": sysm, "prompt": pr, "setup": MARK, "tests": iid,
                        "expected_output": "", "mock_input": "", "kind": "repo_patch",
                        "lang": "en", "code_lang": lang, "objective": "repo_patch", **meta,
                    }
                    ok = try_add_rl(rows_eval if is_ev else rows_repo, c_eval if is_ev else c_repo, q_eval if is_ev else q_repo, lang, row_d, is_ev)
                    if ok:
                        fs = hf.verifier_files(r)
                        gp = harness_root / "graders" / f"{parser}.py"
                        if not gp.exists():
                            gp.write_text(fs["tests/grade.py"], encoding="utf-8")
                        task_obj = {
                            "image": img, "workdir": r["workdir"], "env": r["env"], "files": paths,
                            "parser": parser, "script": fs["tests/test.sh"], "test_patch": r["test_patch"],
                            "config": json.loads(fs["tests/config.json"]),
                        }
                        write_json_atomic(harness_root / "tasks" / f"{iid}.json", task_obj)
                        used_docker_iids.add(iid)
                        written_tasks += 1
                        emitted = True

                # Otherwise try repo_residual (`complete_one_hunk`, withholding 1 real hunk)
                if not emitted:
                    for m in re.finditer(r"(?m)^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@[^\n]*\n", raw_patch):
                        fpath = raw_patch[:m.start()].rsplit("diff --git ", 1)[-1].partition("\n")[0].partition(" b/")[2]
                        flang = LANG.get(fpath.split(".")[-1])
                        if not flang or flang != lang or TEST_PATH_RE.search(fpath):
                            continue
                        tail = raw_patch[m.end():]
                        end_m = re.search(r"(?m)^(?:@@ |diff --git )", tail)
                        hunk = tail[:end_m.start()] if end_m else tail
                        if not hunk.endswith("\n") or any(not ln or ln[0] not in " +-" for ln in hunk.splitlines()):
                            continue
                        before = "".join(x[1:] for x in hunk.splitlines(True) if x[0] != "+")
                        after = "".join(x[1:] for x in hunk.splitlines(True) if x[0] != "-")
                        if before.split() == after.split() or not 24 < len(before) < 2200 or not 24 < len(after) < 2200:
                            continue
                        if tok_len(after.encode("utf-8")) > 512:
                            continue
                        sysm = "Repair the shown source excerpt. Other edits in this ticket will be applied by the environment. Return only the complete revised excerpt."
                        pr = f"{issue[:1050]}\nFile: {fpath}\nBefore:\n{before}"
                        row_d = {
                            "system": sysm, "prompt": pr, "setup": MARK, "tests": iid,
                            "expected_output": "", "mock_input": "", "kind": "repo_residual",
                            "lang": "en", "code_lang": lang, "objective": "complete_one_hunk", **meta,
                        }
                        ok = try_add_rl(rows_eval if is_ev else rows_repo, c_eval if is_ev else c_repo, q_eval if is_ev else q_repo, lang, row_d, is_ev)
                        if ok:
                            fs = hf.verifier_files(r)
                            gp = harness_root / "graders" / f"{parser}.py"
                            if not gp.exists():
                                gp.write_text(fs["tests/grade.py"], encoding="utf-8")
                            task_obj = {
                                "image": img, "workdir": r["workdir"], "env": r["env"], "files": paths,
                                "parser": parser, "script": fs["tests/test.sh"], "test_patch": r["test_patch"],
                                "config": json.loads(fs["tests/config.json"]),
                                "residual": {
                                    "before": before, "old_start": int(m.group(1)), "new_start": int(m.group(2)),
                                    "prefix": raw_patch[:m.start()], "suffix": tail[len(hunk):],
                                },
                            }
                            write_json_atomic(harness_root / "tasks" / f"{iid}.json", task_obj)
                            used_docker_iids.add(iid)
                            written_tasks += 1
                            break

    print(f"  Phase 1 done ({time.time()-t_p1:.1f}s): repo_rl={dict(c_repo)} eval_docker={dict(c_eval)} harness_tasks={written_tasks}", flush=True)

    # =========================================================================
    # PHASE 2: Tier A Zero-Docker Deterministic RL (`code11-tool-v1` + `code11-path-v1`)
    # =========================================================================
    print("[Phase 2] Extracting Tier A zero-Docker RL (tool_call + localize) across all 4 langs...")
    sources = [
        (CACHE / "rebench2.parquet", REBENCH2_SRC, REBENCH2_REV, False),
        (CACHE / "prs-train-00002-of-00003.parquet", SOURCE, PRREV, False),
        (CACHE / "prs-train-00001-of-00003.parquet", SOURCE, PRREV, False),
        (CACHE / "prs-train-00000-of-00003.parquet", SOURCE, PRREV, False),
        *[(p, V21, REV, True) for p in sorted(CACHE.glob("v21-*.parquet"))],
    ]
    ext_for_lang = {"tsx": ".tsx", "typescript": ".ts", "go": ".go", "python": ".py"}
    seen_iids = set()

    def tier_a_done() -> bool:
        return (
            all(c_tool[k] >= v for k, v in q_tool.items())
            and all(c_loc[k] >= v for k, v in q_loc.items())
            and all(c_eval[k] >= v for k, v in q_eval.items())
        )

    def needed_tier_a() -> set[str]:
        return {
            lg for lg in ("tsx", "typescript", "go", "python")
            if c_tool[lg] < q_tool[lg] or c_loc[lg] < q_loc[lg] or c_eval[lg] < q_eval[lg]
        }

    for pfile, src_name, rev, has_qf in sources:
        if tier_a_done() or not pfile.exists():
            continue
        t_src = time.time()
        cols = [
            "instance_id", "repo", "base_commit", "patch", "test_patch",
            "problem_statement", "license", "FAIL_TO_PASS", "PASS_TO_PASS",
        ] + (["quality_flags"] if has_qf else [])
        pf = pq.ParquetFile(pfile)
        for batch in pf.iter_batches(batch_size=512, columns=cols):
            if tier_a_done():
                break
            need = needed_tier_a()
            if not need:
                break
            need_exts = tuple(ext_for_lang[l] for l in need)
            for r in batch.to_pylist():
                iid = r.get("instance_id") or ""
                repo = r.get("repo") or ""
                if not iid or not repo or iid in seen_iids or iid in blocked_tasks:
                    continue
                rl = repo.lower()
                if rl in existing_paired_repos:
                    continue
                is_ev = eval_repo(repo) or (rl in v71_tsx_repos)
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

                if is_ev:
                    if c_eval[lang] >= q_eval[lang]:
                        continue
                else:
                    if c_tool[lang] >= q_tool[lang] and c_loc[lang] >= q_loc[lang]:
                        continue

                hunks = build_diff_outline(path, lang, body)
                if not hunks:
                    continue
                h0 = hunks[0]
                before, after = h0["before"], h0["after"]
                if not 32 <= len(before) <= 2200 or not 24 <= len(after) <= 1800:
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
                preset = 2048 if (len(before) + len(issue_full) > 900 or hval % 10 < 5) else 1024

                meta = {
                    "task": iid, "source": src_name, "revision": rev,
                    "repo": repo, "commit": r["base_commit"], "license": r["license"],
                }

                # Build candidate tool call task
                tool_mode = hval % 4
                if tool_mode == 0:
                    hits_obs = compact_search(
                        [{"path": fp, "line": h0["start"] if fp == path else 12, "snippet": (h0["head"] or sym)[:70]} for fp in cands_rot[:4]],
                        query=sym,
                    )
                    st = WorkingState(repo=repo, ticket=issue_short, found_paths=cands_rot[:4])
                    pr_t, _ = render_step_prompt(st, hits_obs, preset=preset, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                    exp_t = json.dumps({"tool": "outline", "path": path}, ensure_ascii=False)
                    obj_t = "compacted_outline"
                elif tool_mode == 1:
                    st = WorkingState(repo=repo, ticket=issue_short, found_paths=cands_rot[:4], inspected=[f"{path}:outline"])
                    pr_t, _ = render_step_prompt(st, outline_txt, preset=preset, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                    span_end = min(h0["end"], h0["start"] + 75)  # verify_tool_call enforces (ge-gs) <= 80!
                    exp_t = json.dumps({"tool": "read", "path": path, "start": h0["start"], "end": span_end}, ensure_ascii=False)
                    obj_t = "compacted_read_span"
                elif tool_mode == 2:
                    read_obs = f"Read {path} (L{h0['start']}-L{h0['end']}/~{total_hint}):\n{before}"
                    st = WorkingState(repo=repo, ticket=issue_short, found_paths=[path] + other_impl[:1], inspected=[f"{path}:outline", f"{path}:L{h0['start']}-L{h0['end']}"])
                    pr_t, _ = render_step_prompt(st, read_obs, preset=preset, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                    exp_t = json.dumps({"tool": "edit", "path": path, "old": before, "new": after}, ensure_ascii=False)
                    obj_t = "compacted_edit"
                else:
                    err_obs = (
                        make_test_fail_error(lang, path, h0["start"], f2p, sym)
                        if (f2p and hval % 2 == 0)
                        else make_typecheck_error(lang, path, h0["start"], sym)
                    ) + f"\nRead {path} (L{h0['start']}-L{h0['end']}/~{total_hint}):\n{before}"
                    st = WorkingState(repo=repo, ticket=issue_short, found_paths=[path], inspected=[f"{path}:L{h0['start']}-L{h0['end']}"], last_test=f"FAIL {(f2p or 'typecheck')[:75]}")
                    pr_t, _ = render_step_prompt(st, err_obs, preset=preset, as_chat=False, token_fn=lambda s: tok_len(s.encode("utf-8")))
                    exp_t = json.dumps({"tool": "edit", "path": path, "old": before, "new": after}, ensure_ascii=False)
                    obj_t = "compacted_recovery"

                tool_row = {
                    "system": SYSTEM_TOOL_PROMPT, "prompt": pr_t, "setup": "code11-tool-v1", "tests": "",
                    "expected_output": exp_t, "mock_input": "", "kind": "tool_call", "lang": "en",
                    "code_lang": lang, "objective": obj_t, **meta,
                }

                # Build candidate localize task (with candidate list + failing tests)
                cand_list = "\n".join(f"- {fp}" for fp in cands_rot)
                f2p_block = ("\nFailing tests: " + ", ".join(f2p_list[:3])) if f2p_list else ""
                pr_l = (
                    f"Repository: `{repo}` ({lang.upper()})\n"
                    f"Candidate files:\n{cand_list}\n\n"
                    f"Issue: {issue_full[:1100]}{f2p_block}\n"
                    f"Return only the single repository-relative implementation file path most likely to need the fix."
                )
                loc_row = {
                    "system": "Identify the implementation file most likely to need the fix. Return one repository-relative path and no prose.",
                    "prompt": pr_l, "setup": "code11-path-v1", "tests": "", "expected_output": path,
                    "mock_input": "", "kind": "repo_path", "lang": "en", "code_lang": lang,
                    "objective": "localize_from_failure", **meta,
                }

                if is_ev:
                    if c_eval[lang] % 2 == 0:
                        try_add_rl(rows_eval, c_eval, q_eval, lang, tool_row, True)
                    else:
                        try_add_rl(rows_eval, c_eval, q_eval, lang, loc_row, True)
                else:
                    if c_tool[lang] < q_tool[lang]:
                        try_add_rl(rows_tool, c_tool, q_tool, lang, tool_row, False)
                    if c_loc[lang] < q_loc[lang] and len(impl_files) <= 2:
                        try_add_rl(rows_loc, c_loc, q_loc, lang, loc_row, False)

        print(
            f"  after {pfile.name} ({time.time()-t_src:.1f}s): "
            f"tool={dict(c_tool)} loc={dict(c_loc)} eval={dict(c_eval)}",
            flush=True,
        )

    # Supplement TSX Tier A if quotas remain open
    tsx_tool_gap = max(0, q_tool["tsx"] - c_tool["tsx"])
    tsx_loc_gap = max(0, q_loc["tsx"] - c_loc["tsx"])
    if tsx_tool_gap > 0 or tsx_loc_gap > 0:
        s_tool, s_loc = build_synth_tsx_ui_rl_rows(
            tok_len, blocked_q, seen_rl_keys, seen_rl_q,
            max_tool_rows=min(240, tsx_tool_gap),
            max_loc_rows=min(200, tsx_loc_gap),
        )
        for r in s_tool:
            if c_tool["tsx"] < q_tool["tsx"]:
                rows_tool.append(r)
                c_tool["tsx"] += 1
        for r in s_loc:
            if c_loc["tsx"] < q_loc["tsx"]:
                rows_loc.append(r)
                c_loc["tsx"] += 1
        print(f"  after disjoint TSX UI-rule synth: tool={dict(c_tool)} loc={dict(c_loc)}")

    # Write staged files atomically
    out_train = {
        "v71_tool_rl_train.jsonl": rows_tool,
        "v71_localize_rl_train.jsonl": rows_loc,
        "v71_repo_rl_train.jsonl": rows_repo,
    }
    eval_path = OUT / "eval/v71_rl_eval.jsonl"
    write_jsonl_atomic(eval_path, rows_eval)

    manifest = {
        "version": "v7.1_tahap4_rl_staging",
        "note": "Staged in data/code11_post/rl/ and harness_v71/ without mutating v7.0 rl_train_data/. Merged atomically by seal_v71_code_bugfix.py.",
        "harness_tasks_written": written_tasks,
        "files": {},
        "eval_file": {
            "path": "data/code11_post/eval/v71_rl_eval.jsonl",
            "rows": len(rows_eval),
            "sha256": sha256_file(eval_path),
            "by_code_lang": dict(Counter(r["code_lang"] for r in rows_eval)),
            "by_setup": dict(Counter(r["setup"] for r in rows_eval)),
            "by_len_tier": dict(Counter(r["len_tier"] for r in rows_eval)),
            "by_objective": dict(Counter(r["objective"] for r in rows_eval)),
        },
        "totals": {
            "train_rows": 0,
            "by_code_lang": Counter(),
            "by_setup": Counter(),
            "by_len_tier": Counter(),
            "by_objective": Counter(),
            "max_prompt_tok_bpe": 0,
        },
    }

    for fname, rlist in out_train.items():
        fpath = OUT / "rl" / fname
        write_jsonl_atomic(fpath, rlist)
        langs = Counter(r["code_lang"] for r in rlist)
        setups = Counter(r["setup"] for r in rlist)
        tiers = Counter(r["len_tier"] for r in rlist)
        objs = Counter(r["objective"] for r in rlist)
        max_tb = max((r["tok_bpe"] for r in rlist), default=0)
        manifest["files"][fname] = {
            "rows": len(rlist),
            "max_prompt_tok_bpe": max_tb,
            "sha256": sha256_file(fpath),
            "by_code_lang": dict(langs),
            "by_setup": dict(setups),
            "by_len_tier": dict(tiers),
            "by_objective": dict(objs),
        }
        manifest["totals"]["train_rows"] += len(rlist)
        manifest["totals"]["by_code_lang"].update(langs)
        manifest["totals"]["by_setup"].update(setups)
        manifest["totals"]["by_len_tier"].update(tiers)
        manifest["totals"]["by_objective"].update(objs)
        manifest["totals"]["max_prompt_tok_bpe"] = max(manifest["totals"]["max_prompt_tok_bpe"], max_tb)

    for k in ("by_code_lang", "by_setup", "by_len_tier", "by_objective"):
        manifest["totals"][k] = dict(manifest["totals"][k])

    write_json_atomic(OUT / "rl/v71_rl_manifest.json", manifest)

    print(f"\n[Tahap 4.1+4.2 COMPLETE in {time.time()-t0:.1f}s]")
    print(f"  TOTAL staged RL train : {manifest['totals']['train_rows']:,} (max_prompt_tok_bpe={manifest['totals']['max_prompt_tok_bpe']})")
    print(f"  by_setup              : {manifest['totals']['by_setup']}")
    print(f"  by_code_lang          : {manifest['totals']['by_code_lang']}")
    print(f"  by_len_tier           : {manifest['totals']['by_len_tier']}")
    print(f"  by_objective          : {manifest['totals']['by_objective']}")
    print(f"  staged RL eval        : {manifest['eval_file']['rows']} | langs={manifest['eval_file']['by_code_lang']} | setups={manifest['eval_file']['by_setup']}")
    print(f"  harness_v71 tasks     : {written_tasks}")


if __name__ == "__main__":
    main()
