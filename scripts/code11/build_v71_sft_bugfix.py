#!/usr/bin/env python3
"""Tahap 2 (v7.1): Build Multi-Scale (512/1024/2048) Bug-Fixing SFT Datasets for #1.

Focuses strictly on TS, TSX, Go, and Python end-to-end bug fixing under the unified
3-Layer Compaction Engine (`scripts/agent_compaction/`, `unified_json_v1` schema).

Produces 4 standalone, zero-leak, deduplicated SFT files in `data/code11_post/sft/`
(WITHOUT mutating sealed v7.0 `sft_train_data/` — atomic v7.1 merge happens in Tahap 4):
  - `data/code11_post/sft/v71_ticket_edit_train.jsonl`     (~10K: 2048-safe real edits + multi-file edits)
  - `data/code11_post/sft/v71_compacted_steps_train.jsonl` (~12K: 5-step + 2-file cross-file chains, 1024 & 2048 budgets)
  - `data/code11_post/sft/v71_recovery_loops_train.jsonl`  (~6K:  empty-search, test-fail, typecheck-fail, oversized-read recovery)
  - `data/code11_post/sft/v71_file_disambig_train.jsonl`   (~3.2K: multi-candidate search disambiguation, shuffled hits)
  - `data/code11_post/sft/v71_sft_manifest.json`           (counts, language/objective/tier breakdown, SHA256, audit proof)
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
    compact_test_error,
    parse_tool_call,
    render_step_prompt,
)
from compacted_steps import (
    COMMON_WORDS,
    TEST_PATH_RE,
    build_diff_outline,
    clean,
    render_truthful_hunk_outline,
)
from corpus import BAD, CACHE, LICENSE, SKIP, eval_repo, native
from merge_posttrain import prompt as extract_prompt, qhash, valid
from tickets import BLOCK, LANG, OUT, PRREV, REV, SOURCE, V21, compact, safe, sections

REBENCH2_SRC = "nebius/SWE-rebench-V2"
REBENCH2_REV = "d7608f017a29ab256400ad4b73d5248d97204966"

AI_LEAK_RE = re.compile(
    r"(?:\bAs an AI language model\b|\bAs a large language model\b|\bI am ChatGPT\b|\bdeveloped by OpenAI\b|\bI'm Claude\b)",
    re.I,
)
PLACEHOLDER_RE = re.compile(
    r"(?:IMPLEMENT_MISSING_TSX_BLOCK|\[INSERT_CODE_HERE\]|\[YOUR_ANSWER_HERE\]|\bLorem ipsum\b)",
    re.I,
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        Path(tmp_name).replace(path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
            f.write("\n")
        Path(tmp_name).replace(path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def order_sft_row(r: dict) -> dict:
    lead = ["text", "family", "lang", "code_lang", "objective"]
    out = {}
    for k in lead:
        if k in r:
            v = r[k]
            out[k] = v.replace("\r\n", "\n").replace("\r", "\n") if isinstance(v, str) else v
    for k, v in r.items():
        if k not in out:
            out[k] = v.replace("\r\n", "\n").replace("\r", "\n") if isinstance(v, str) else v
    return out


def tier_for(toks: int) -> str:
    if toks <= 512:
        return "512"
    if toks <= 1024:
        return "1024"
    return "2048"


def load_blocklists():
    """Load all blocked eval repos, tasks, eval prompt qhashes, and existing v7.0 SFT hashes."""
    res_path = OUT / "v71_eval_repos.json"
    if not res_path.exists():
        raise FileNotFoundError(f"Run build_v71_eval_holdouts.py first: missing {res_path}")
    res = json.loads(res_path.read_text(encoding="utf-8"))

    blocked_repos = set(res["existing_paired_repos"]) | set(res["v71_tsx_eval_repos"])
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

    # Existing v7.0 SFT text hashes + prompt hashes for coding rows to guarantee 0 duplicates
    seen_text = set()
    sft_train = ROOT / "sft_train_data/train.jsonl"
    if sft_train.exists():
        with sft_train.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                t = r.get("text", "")
                if t:
                    seen_text.add(hashlib.sha256(t.encode("utf-8")).digest())

    return blocked_repos, blocked_tasks, blocked_q, seen_text


def pick_anchor_symbol(issue: str, before: str, head: str, path: str) -> str:
    syms = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{4,}\b", before))
    shared = [s for s in syms if s in issue and s.lower() not in COMMON_WORDS]
    if shared:
        return max(shared, key=lambda s: (len(s), s))
    head_syms = [
        s for s in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{4,}\b", head)
        if s.lower() not in COMMON_WORDS
    ]
    if head_syms:
        return max(head_syms, key=len)
    code_syms = [s for s in syms if s.lower() not in COMMON_WORDS]
    if code_syms:
        return max(code_syms, key=lambda s: (len(s), s))
    return Path(path).stem


def make_distractor_paths(path: str, lang: str, test_paths: list[str], other_impl: list[str]) -> list[str]:
    """Build 3-5 realistic sibling/test/mock/types candidate paths alongside true `path`."""
    p = Path(path)
    parent = "" if str(p.parent) == "." else str(p.parent) + "/"
    stem = p.stem
    cands = [path]
    for tp in test_paths[:2]:
        if tp not in cands:
            cands.append(tp)
    for op in other_impl[:1]:
        if op not in cands:
            cands.append(op)

    if lang == "tsx":
        extras = [
            f"{parent}__tests__/{stem}.test.tsx",
            f"{parent}{stem}.stories.tsx",
            f"{parent}{stem}.types.ts",
            f"{parent}mocks/{stem}Mock.tsx",
        ]
    elif lang == "typescript":
        extras = [
            f"{parent}{stem}.spec.ts",
            f"{parent}{stem}.types.ts",
            f"{parent}__mocks__/{stem}.ts",
            f"{parent}index.ts",
        ]
    elif lang == "go":
        extras = [
            f"{parent}{stem}_test.go",
            f"{parent}{stem}_mock.go",
            f"{parent}types.go",
        ]
    else:
        extras = [
            f"{parent}test_{stem}.py",
            f"{parent}conftest.py",
            f"{parent}types.py",
        ]

    for ex in extras:
        if ex not in cands and len(cands) < 5:
            cands.append(ex)
    return cands[:5]


def make_typecheck_error(lang: str, path: str, line_no: int, sym: str) -> str:
    if lang in ("tsx", "typescript"):
        raw = f"{path}({line_no},12): error TS2345: Argument of type 'string | undefined' is not assignable to parameter in `{sym}`."
    elif lang == "go":
        raw = f"{path}:{line_no}:9: cannot use value in `{sym}` (mismatched types)"
    else:
        raw = f"{path}:{line_no}: error: Incompatible return value type in `{sym}` (got Optional, expected concrete type)"
    return compact_test_error(lang, raw, test_name="typecheck")


def make_test_fail_error(lang: str, path: str, line_no: int, f2p: str, sym: str) -> str:
    tname = f2p[:110] if f2p else f"test_{sym}"
    if lang in ("tsx", "typescript"):
        raw = (
            f"FAIL  {tname}\n"
            f"  AssertionError: expected `{sym}` behavior to match specification\n"
            f"  at {path}:{line_no}:5\n"
            f"  - Expected\n  + Received"
        )
    elif lang == "go":
        raw = (
            f"--- FAIL: {tname} (0.01s)\n"
            f"    {path}:{line_no}: unexpected result from {sym}\n"
            f"FAIL"
        )
    else:
        raw = (
            f"FAILED {tname}\n"
            f"{path}:{line_no}: AssertionError: {sym} returned unexpected value"
        )
    return compact_test_error(lang, raw, test_name=tname)


def build_synth_tsx_ui_train_rows(
    tok_len,
    blocked_q: set,
    seen_text: set,
    max_rows: int = 1800,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Build clean multi-file React/TSX conditional UI-rule training chains.

    Uses strictly disjoint synthetic repos (`v71-ui-train/*`) and completely disjoint
    domains (e-commerce cart, shipping, loyalty points, inventory, event booking,
    notification preferences, media player, calendar scheduling) — ZERO overlap with
    `eval-ui-rules/*` (productLine, featureGates, RBAC, billing overdue).
    Returns (compacted_rows, recovery_rows, disambig_rows).
    """
    # (domain, repo_slug, comp, rule_file, fn_name, param_type, prop_a, prop_b, bug_expr, fix_expr, ticket, test_name)
    templates = [
        ("cart", "free-shipping-bar", "FreeShippingBanner", "src/logic/shippingPolicy.ts", "showFreeShippingBanner",
         "ShippingTier", "tier", "subtotal",
         "subtotal >= 50 || tier === 'EXPRESS'", "subtotal >= 50 && tier !== 'EXPRESS'",
         "Hide FreeShippingBanner for EXPRESS shipping tier even when subtotal >= 50.",
         "src/ui/FreeShippingBanner.test.tsx > hides banner for EXPRESS"),
        ("cart", "coupon-input", "PromoCodeField", "src/logic/discountPolicy.ts", "canApplyPromoCode",
         "CartMode", "cartMode", "hasGiftCard",
         "cartMode === 'STANDARD' || !hasGiftCard", "cartMode === 'STANDARD' && !hasGiftCard",
         "PromoCodeField must stay hidden when the cart already contains a gift card.",
         "src/ui/PromoCodeField.test.tsx > hides when hasGiftCard is true"),
        ("loyalty", "points-redeem", "RedeemPointsToggle", "src/logic/loyaltyRules.ts", "isRedemptionAllowed",
         "MemberLevel", "level", "pointsBalance",
         "pointsBalance >= 500 || level === 'GOLD'", "pointsBalance >= 500 && (level === 'GOLD' || level === 'PLATINUM')",
         "Only GOLD and PLATINUM members with at least 500 points should see RedeemPointsToggle.",
         "src/ui/RedeemPointsToggle.test.tsx > requires GOLD/PLATINUM and >=500 pts"),
        ("loyalty", "birthday-perk", "BirthdayRewardCard", "src/logic/loyaltyRules.ts", "showBirthdayReward",
         "RewardStatus", "isBirthMonth", "alreadyClaimed",
         "isBirthMonth || !alreadyClaimed", "isBirthMonth && !alreadyClaimed",
         "Hide BirthdayRewardCard once the reward has already been claimed.",
         "src/ui/BirthdayRewardCard.test.tsx > hides claimed reward"),
        ("inventory", "low-stock-pill", "LowStockIndicator", "src/logic/stockDisplay.ts", "shouldShowLowStock",
         "StockState", "quantity", "isPreorder",
         "quantity <= 5 && !isPreorder", "quantity > 0 && quantity <= 5 && !isPreorder",
         "LowStockIndicator should not show when quantity is 0 (out-of-stock badge handles 0).",
         "src/ui/LowStockIndicator.test.tsx > hides when quantity is 0"),
        ("inventory", "backorder-cta", "BackorderNotice", "src/logic/stockDisplay.ts", "canPlaceBackorder",
         "WarehouseFlag", "quantity", "allowBackorder",
         "quantity === 0 || allowBackorder", "quantity === 0 && allowBackorder",
         "Show BackorderNotice only when item is out of stock (quantity === 0) AND allowBackorder is true.",
         "src/ui/BackorderNotice.test.tsx > only shows when out of stock and allowed"),
        ("booking", "early-checkin", "EarlyCheckinOption", "src/logic/stayOptions.ts", "showEarlyCheckin",
         "RoomClass", "roomClass", "arrivalHour",
         "arrivalHour < 14 && roomClass !== 'ECONOMY'", "arrivalHour < 14 && (roomClass === 'SUITE' || roomClass === 'DELUXE')",
         "EarlyCheckinOption should only render for SUITE or DELUXE bookings arriving before 14:00.",
         "src/ui/EarlyCheckinOption.test.tsx > restricts to SUITE/DELUXE before 14h"),
        ("booking", "cancel-free-badge", "FreeCancelBadge", "src/logic/stayOptions.ts", "isFreeCancellation",
         "RatePlan", "hoursUntilCheckin", "ratePlan",
         "hoursUntilCheckin >= 24", "hoursUntilCheckin >= 24 && ratePlan !== 'NON_REFUNDABLE'",
         "Never render FreeCancelBadge on NON_REFUNDABLE rate plans even when check-in is >24h away.",
         "src/ui/FreeCancelBadge.test.tsx > hides on NON_REFUNDABLE"),
        ("notify", "sms-digest", "SmsAlertSwitch", "src/logic/channelRules.ts", "canEnableSmsAlerts",
         "ChannelPref", "phoneVerified", "quietHoursActive",
         "phoneVerified || !quietHoursActive", "phoneVerified && !quietHoursActive",
         "SmsAlertSwitch must be hidden unless phoneVerified is true and quietHoursActive is false.",
         "src/ui/SmsAlertSwitch.test.tsx > requires verified phone and non-quiet hours"),
        ("notify", "push-upsell", "PushOptInBanner", "src/logic/channelRules.ts", "shouldPromptPushOptIn",
         "PushState", "permission", "dismissedCount",
         "permission === 'default' && dismissedCount <= 3", "permission === 'default' && dismissedCount < 3",
         "Stop showing PushOptInBanner once the user has dismissed it 3 times.",
         "src/ui/PushOptInBanner.test.tsx > stops at 3 dismissals"),
        ("media", "hd-badge", "UltraHdBadge", "src/logic/playbackRules.ts", "showUltraHdBadge",
         "StreamCodec", "resolution", "hdrSupported",
         "resolution === '4K' || hdrSupported", "resolution === '4K' && hdrSupported",
         "UltraHdBadge requires both 4K resolution and hdrSupported to be true.",
         "src/ui/UltraHdBadge.test.tsx > requires 4K and hdrSupported"),
        ("media", "offline-dl", "DownloadEpisodeButton", "src/logic/playbackRules.ts", "canDownloadEpisode",
         "LicenseType", "offlineAllowed", "storageFreeMb",
         "offlineAllowed && storageFreeMb > 100", "offlineAllowed && storageFreeMb >= 250",
         "Require at least 250 MB free storage before showing DownloadEpisodeButton.",
         "src/ui/DownloadEpisodeButton.test.tsx > enforces 250MB threshold"),
        ("calendar", "recurring-edit", "EditSeriesButton", "src/logic/eventRules.ts", "canEditEntireSeries",
         "EventRole", "isRecurring", "isOrganizer",
         "isRecurring || isOrganizer", "isRecurring && isOrganizer",
         "Only organizers of recurring events should see EditSeriesButton.",
         "src/ui/EditSeriesButton.test.tsx > hides for attendees"),
        ("calendar", "conflict-warn", "ScheduleConflictBanner", "src/logic/eventRules.ts", "hasVisibleConflict",
         "OverlapKind", "overlapCount", "ignoreAllDay",
         "overlapCount >= 0 && !ignoreAllDay", "overlapCount > 0 && !ignoreAllDay",
         "ScheduleConflictBanner must not show when overlapCount is 0.",
         "src/ui/ScheduleConflictBanner.test.tsx > hides when overlapCount is 0"),
        ("search", "saved-filter", "SaveFilterButton", "src/logic/filterRules.ts", "canSaveSearchFilter",
         "FilterState", "activeFilterCount", "isGuest",
         "activeFilterCount > 0 || !isGuest", "activeFilterCount > 0 && !isGuest",
         "Guest users must not see SaveFilterButton even when filters are active.",
         "src/ui/SaveFilterButton.test.tsx > hides for guest users"),
        ("search", "clear-all", "ClearFiltersLink", "src/logic/filterRules.ts", "showClearFilters",
         "FilterState", "activeFilterCount", "isLocked",
         "activeFilterCount > 0", "activeFilterCount > 0 && !isLocked",
         "Hide ClearFiltersLink when the filter bar is locked by a preset.",
         "src/ui/ClearFiltersLink.test.tsx > hides when locked"),
    ]

    comp_rows, rec_rows, dis_rows = [], [], []
    emit_count = 0

    def try_emit(target_list, obj_name, st, obs, ans, repo, iid):
        nonlocal emit_count
        if emit_count >= max_rows:
            return
        if parse_tool_call(ans) is None:
            return
        p_chat, _ = render_step_prompt(
            st, obs, preset=2048 if (emit_count % 3 == 0) else 1024,
            token_fn=lambda s: tok_len(s.encode("utf-8")),
        )
        full = p_chat + ans + "<|end|>"
        tb = tok_len(full.encode("utf-8"))
        if tb > 2048:
            return
        if qhash(extract_prompt({"text": full})) in blocked_q:
            return
        kh = hashlib.sha256(full.encode("utf-8")).digest()
        if kh in seen_text:
            return
        row = order_sft_row({
            "text": full,
            "family": "coding",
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
        if not valid("sft", row):
            return
        seen_text.add(kh)
        target_list.append(row)
        emit_count += 1

    variants = ("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8")
    for v_idx, vtag in enumerate(variants):
        for dom, slug, comp, rule_path, fn_name, ptype, pa, pb, bug_e, fix_e, ticket, tname in templates:
            if emit_count >= max_rows:
                break
            repo = f"v71-ui-train/{dom}-{slug}-{vtag}"
            while eval_repo(repo):
                repo += "-tr"
            iid = f"v71-ui-train__{dom}-{slug}-{vtag}"
            comp_path = f"src/ui/{comp}.tsx"
            test_path = f"src/ui/{comp}.test.tsx"
            story_path = f"src/ui/{comp}.stories.tsx"
            types_path = f"src/logic/{dom}Types.ts"

            # Vary whether the bug is in the rule file, the TSX component guard, or both (multi-file!)
            mode = v_idx % 3
            if mode == 0:
                old_code = f"export function {fn_name}({pa}: any, {pb}: any): boolean {{\n  return {bug_e};\n}}"
                new_code = f"export function {fn_name}({pa}: any, {pb}: any): boolean {{\n  return {fix_e};\n}}"
                target_path = comp_path if v_idx % 2 == 1 else rule_path
                if target_path == comp_path:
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
            elif mode == 1:
                # Component guard bug with disabled/hidden prop
                target_path = comp_path
                ticket = f"{ticket} Also return null when `forceHide` is true in `{comp}`."
                old_code = (
                    f"export const {comp}: React.FC<{comp}Props> = ({{ {pa}, {pb}, forceHide = false }}) => {{\n"
                    f"  const visible = {fn_name}({pa}, {pb});\n"
                    f"  if (!visible && !forceHide) return null;\n"
                    f"  return <section data-testid=\"{slug}\">{comp}</section>;\n"
                    f"}};"
                )
                new_code = (
                    f"export const {comp}: React.FC<{comp}Props> = ({{ {pa}, {pb}, forceHide = false }}) => {{\n"
                    f"  const visible = {fn_name}({pa}, {pb});\n"
                    f"  if (forceHide || !visible) return null;\n"
                    f"  return <section data-testid=\"{slug}\">{comp}</section>;\n"
                    f"}};"
                )
            else:
                # Multi-file: rule fixed first, now step 2 edits TSX component wrapper
                target_path = comp_path
                ticket = f"{ticket} Update both `{rule_path}` and `{comp_path}` so `{comp}` also respects `isCompact`."
                old_code = (
                    f"export const {comp}: React.FC<{comp}Props> = ({{ {pa}, {pb}, isCompact = false }}) => {{\n"
                    f"  if (!{fn_name}({pa}, {pb})) return null;\n"
                    f"  return <aside data-testid=\"{slug}\">{comp}</aside>;\n"
                    f"}};"
                )
                new_code = (
                    f"export const {comp}: React.FC<{comp}Props> = ({{ {pa}, {pb}, isCompact = false }}) => {{\n"
                    f"  if (isCompact || !{fn_name}({pa}, {pb})) return null;\n"
                    f"  return <aside data-testid=\"{slug}\">{comp}</aside>;\n"
                    f"}};"
                )

            # Rotate candidate order deterministically so answer isn't always first
            cands = [test_path, story_path, target_path, types_path]
            rot = v_idx % len(cands)
            cands = cands[rot:] + cands[:rot]

            st_search = WorkingState(repo=repo, ticket=ticket)
            act_search = json.dumps({"tool": "search", "query": comp}, ensure_ascii=False)
            try_emit(comp_rows, "compacted_search", st_search, "Workspace: compacted repository harness. Start with search or outline.", act_search, repo, iid)

            dis_obs = compact_search(
                [{"path": fp, "line": 18 if fp == target_path else 9, "snippet": f"{comp} / {fn_name}"} for fp in cands],
                query=comp,
            )
            st_dis = WorkingState(repo=repo, ticket=ticket, found_paths=cands)
            act_outline = json.dumps({"tool": "outline", "path": target_path}, ensure_ascii=False)
            try_emit(dis_rows, "v71_file_disambig", st_dis, dis_obs, act_outline, repo, iid)

            outline_txt = (
                f"Outline {target_path} (~96 lines):\n"
                f"L1-L14: imports & {comp}Props interface\n"
                f"L15-L34: {comp} / {fn_name}\n"
                f"L35-L96: [remaining component helpers]"
            )
            st_read = WorkingState(repo=repo, ticket=ticket, found_paths=cands, inspected=[f"{target_path}:outline"])
            act_read = json.dumps({"tool": "read", "path": target_path, "start": 15, "end": 34}, ensure_ascii=False)
            try_emit(comp_rows, "compacted_read", st_read, outline_txt, act_read, repo, iid)

            read_obs = f"Read {target_path} (L15-L34/~96):\n{old_code}"
            edited_prior = [f"{rule_path}:L10-L20"] if mode == 2 else []
            st_edit = WorkingState(
                repo=repo, ticket=ticket, found_paths=cands[:3],
                inspected=[f"{target_path}:outline", f"{target_path}:L15-L34"],
                edited=edited_prior,
            )
            act_edit = json.dumps({"tool": "edit", "path": target_path, "old": old_code, "new": new_code}, ensure_ascii=False)
            try_emit(
                comp_rows,
                "compacted_edit_second_file" if mode == 2 else "compacted_edit",
                st_edit, read_obs, act_edit, repo, iid,
            )

            edit_obs = compact_edit_result(target_path, 15, 34, True) + f" Verify: {tname}"
            st_test = WorkingState(repo=repo, ticket=ticket, found_paths=[target_path], edited=edited_prior + [f"{target_path}:L15-L34"])
            act_test = json.dumps({"tool": "run_test", "test": tname}, ensure_ascii=False)
            try_emit(comp_rows, "compacted_test", st_test, edit_obs, act_test, repo, iid)

            # Recovery step from vitest failure
            rec_obs = make_test_fail_error("tsx", target_path, 17, tname, fn_name) + f"\nRead {target_path} (L15-L34/~96):\n{old_code}"
            st_rec = WorkingState(repo=repo, ticket=ticket, found_paths=[target_path], inspected=[f"{target_path}:L15-L34"], last_test=f"FAIL {tname[:70]}")
            try_emit(rec_rows, "recovery_edit_test_fail", st_rec, rec_obs, act_edit, repo, iid)

    return comp_rows, rec_rows, dis_rows


def main() -> None:
    t0 = time.time()
    tok_len = native()
    print("[Tahap 2] Loading blocklists and existing v7.0 SFT hashes...")
    blocked_repos, blocked_tasks, blocked_q, seen_text = load_blocklists()
    print(f"  blocked_repos={len(blocked_repos)}, blocked_tasks={len(blocked_tasks)}, blocked_q={len(blocked_q)}, existing_v70_sft_hashes={len(seen_text)}")

    # Per-subdataset per-language quotas (Total target ~31.2K rows, balanced across 4 langs)
    q_ticket = {"tsx": 2500, "typescript": 2500, "go": 2500, "python": 2500}
    q_compact = {"tsx": 3000, "typescript": 3000, "go": 3000, "python": 3000}
    q_recov = {"tsx": 1500, "typescript": 1500, "go": 1500, "python": 1500}
    q_disambig = {"tsx": 800, "typescript": 800, "go": 800, "python": 800}

    c_ticket, c_compact, c_recov, c_disambig = Counter(), Counter(), Counter(), Counter()
    rows_ticket, rows_compact, rows_recov, rows_disambig = [], [], [], []

    def all_done() -> bool:
        return (
            all(c_ticket[k] >= v for k, v in q_ticket.items())
            and all(c_compact[k] >= v for k, v in q_compact.items())
            and all(c_recov[k] >= v for k, v in q_recov.items())
            and all(c_disambig[k] >= v for k, v in q_disambig.items())
        )

    def needed_langs() -> set[str]:
        need = set()
        for lg in ("tsx", "typescript", "go", "python"):
            if (
                c_ticket[lg] < q_ticket[lg]
                or c_compact[lg] < q_compact[lg]
                or c_recov[lg] < q_recov[lg]
                or c_disambig[lg] < q_disambig[lg]
            ):
                need.add(lg)
        return need

    def try_add(target_list, counter, quota, lang: str, text: str, obj_name: str, meta: dict, expect_tool_json: bool) -> bool:
        if counter[lang] >= quota[lang]:
            return False
        if "<function=" in text or "\r" in text:
            return False
        if AI_LEAK_RE.search(text) or PLACEHOLDER_RE.search(text):
            return False
        ans = text.rsplit("<|assistant|>", 1)[-1].removesuffix("<|end|>")
        if ans.count("```") % 2 != 0:
            return False
        if expect_tool_json and parse_tool_call(ans) is None:
            return False
        tb = tok_len(text.encode("utf-8"))
        if tb > 2048 or tb < 32:
            return False
        pr = extract_prompt({"text": text})
        if qhash(pr) in blocked_q:
            return False
        kh = hashlib.sha256(text.encode("utf-8")).digest()
        if kh in seen_text:
            return False
        row = order_sft_row({
            "text": text,
            "family": "coding",
            "lang": "en",
            "code_lang": lang,
            "objective": obj_name,
            **meta,
            "tok_est": tb,
            "len_tier": tier_for(tb),
            "tok_bpe": tb,
        })
        if not valid("sft", row):
            return False
        seen_text.add(kh)
        target_list.append(row)
        counter[lang] += 1
        return True

    # Priority order:
    # 1) rebench2.parquet (rich FAIL_TO_PASS + tests, unused!)
    # 2) prs-train-00002-of-00003.parquet (brand new shard!)
    # 3) prs-train-00001 & prs-train-00000 & v21-*.parquet (for 2048-budget steps, recovery, disambig, and extra TSX hunks not in v7.0!)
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
                if eval_repo(repo) or rl in blocked_repos:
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

                # Prioritize TSX file if any TSX file is present and TSX still needs rows
                impl_files.sort(key=lambda pair: (0 if pair[0].endswith(".tsx") else 1, pair[0]))

                issue_full = clean(compact(r["problem_statement"]))
                issue_short = issue_full[:760]
                f2p_list = [clean(x) for x in (r.get("FAIL_TO_PASS") or []) if x]
                f2p = f2p_list[0] if f2p_list else ""
                test_paths = [x for x, _ in sections(clean(r.get("test_patch") or "")) if x not in {fp for fp, _ in impl_files}]
                hval = int(hashlib.md5(iid.encode("utf-8")).hexdigest()[:6], 16)

                # --- Sub-dataset 2.1: ticket_edit (multi-scale up to 2048 tokens) ---
                for fp, body in impl_files[:3]:
                    lg = LANG[fp.split(".")[-1]]
                    if c_ticket[lg] >= q_ticket[lg]:
                        continue
                    hunks = build_diff_outline(fp, lg, body)
                    meta = {
                        "task": iid, "source": src_name, "revision": rev,
                        "repo": repo, "commit": r["base_commit"], "license": r["license"],
                    }
                    for h_idx, hk in enumerate(hunks[:3]):
                        if c_ticket[lg] >= q_ticket[lg]:
                            break
                        before, after = hk["before"], hk["after"]
                        if not 32 <= min(len(before), len(after)) or max(len(before), len(after)) > 4800:
                            continue
                        sysmsg = "Return the revised source excerpt only."
                        prompt_txt = f"{issue_full[:1100]}\nFile: {fp}\nBefore:\n{before}"
                        full = f"<|system|>{sysmsg}<|user|>{prompt_txt}<|assistant|>{after}<|end|>"
                        try_add(rows_ticket, c_ticket, q_ticket, lg, full, "ticket_edit", meta, expect_tool_json=False)

                # --- Sub-datasets 2.2, 2.3, 2.4 on primary (+ secondary) implementation file ---
                path, body = impl_files[0]
                lang = LANG[path.split(".")[-1]]
                if not (
                    c_compact[lang] < q_compact[lang]
                    or c_recov[lang] < q_recov[lang]
                    or c_disambig[lang] < q_disambig[lang]
                ):
                    continue

                hunks = build_diff_outline(path, lang, body)
                if not hunks:
                    continue
                h0 = hunks[0]
                before, after = h0["before"], h0["after"]
                if not 36 <= len(before) <= 2600 or not 28 <= len(after) <= 2600:
                    continue

                sym = pick_anchor_symbol(issue_short, before, h0["head"], path)
                total_hint = max(h0["end"] + 45, 180)
                outline_txt = render_truthful_hunk_outline(path, hunks, total_hint)
                other_impl_paths = [fp for fp, _ in impl_files[1:]]
                cands = make_distractor_paths(path, lang, test_paths, other_impl_paths)
                # Deterministic rotation so true path is not always index 0!
                rot = hval % len(cands)
                cands_rot = cands[rot:] + cands[:rot]

                meta = {
                    "task": iid, "source": src_name, "revision": rev,
                    "repo": repo, "commit": r["base_commit"], "license": r["license"],
                }

                # Choose 1024 vs 2048 budget: ~55% 2048 (to genuinely exercise BUDGET_2048!)
                preset = 2048 if (len(before) + len(after) > 1050 or hval % 11 < 6) else 1024

                # 2.2 Compacted Agentic Chain
                if c_compact[lang] < q_compact[lang]:
                    st_search = WorkingState(repo=repo, ticket=issue_short)
                    obs_start = "Workspace: compacted repository harness. Start with search or outline."
                    act_search = json.dumps({"tool": "search", "query": sym}, ensure_ascii=False)

                    hits_obs = compact_search(
                        [{"path": fp, "line": h0["start"] if fp == path else 14, "snippet": (h0["head"] or sym)[:72]} for fp in cands_rot[:4]],
                        query=sym,
                    )
                    st_outline = WorkingState(repo=repo, ticket=issue_short, found_paths=cands_rot[:4])
                    act_outline = json.dumps({"tool": "outline", "path": path}, ensure_ascii=False)

                    st_read = WorkingState(repo=repo, ticket=issue_short, found_paths=cands_rot[:4], inspected=[f"{path}:outline"])
                    act_read = json.dumps({"tool": "read", "path": path, "start": h0["start"], "end": h0["end"]}, ensure_ascii=False)

                    read_obs = f"Read {path} (L{h0['start']}-L{h0['end']}/~{total_hint}):\n{before}"
                    st_edit = WorkingState(
                        repo=repo, ticket=issue_short, found_paths=[path] + other_impl_paths[:2],
                        inspected=[f"{path}:outline", f"{path}:L{h0['start']}-L{h0['end']}"],
                    )
                    act_edit = json.dumps({"tool": "edit", "path": path, "old": before, "new": after}, ensure_ascii=False)

                    edit_obs = compact_edit_result(path, h0["start"], h0["end"], True)
                    if f2p:
                        edit_obs += f" Failing check to verify: {f2p[:140]}"
                    st_test = WorkingState(repo=repo, ticket=issue_short, found_paths=[path], edited=[f"{path}:L{h0['start']}-L{h0['end']}"])
                    act_test = json.dumps({"tool": "run_test", "test": f2p[:180]}, ensure_ascii=False) if f2p else ""

                    chain = [
                        ("compacted_search", st_search, obs_start, act_search),
                        ("compacted_outline", st_outline, hits_obs, act_outline),
                        ("compacted_read", st_read, outline_txt, act_read),
                        ("compacted_edit", st_edit, read_obs, act_edit),
                    ]
                    if act_test:
                        chain.append(("compacted_test", st_test, edit_obs, act_test))

                    # Multi-file cross-file second edit step when PR touches >= 2 implementation files!
                    if len(impl_files) >= 2:
                        p2, b2 = impl_files[1]
                        l2 = LANG[p2.split(".")[-1]]
                        h2s = build_diff_outline(p2, l2, b2)
                        if h2s and 36 <= len(h2s[0]["before"]) <= 2200 and 28 <= len(h2s[0]["after"]) <= 2200:
                            h2 = h2s[0]
                            th2 = max(h2["end"] + 40, 160)
                            read_obs2 = (
                                compact_edit_result(path, h0["start"], h0["end"], True)
                                + f"\nRead {p2} (L{h2['start']}-L{h2['end']}/~{th2}):\n{h2['before']}"
                            )
                            st_edit2 = WorkingState(
                                repo=repo, ticket=issue_short,
                                found_paths=[path, p2],
                                inspected=[f"{path}:L{h0['start']}-L{h0['end']}", f"{p2}:L{h2['start']}-L{h2['end']}"],
                                edited=[f"{path}:L{h0['start']}-L{h0['end']}"],
                            )
                            act_edit2 = json.dumps({"tool": "edit", "path": p2, "old": h2["before"], "new": h2["after"]}, ensure_ascii=False)
                            chain.append(("compacted_edit_second_file", st_edit2, read_obs2, act_edit2))

                    for obj_name, st_obj, obs_str, ans_str in chain:
                        if c_compact[lang] >= q_compact[lang]:
                            break
                        p_chat, _ = render_step_prompt(
                            st_obj, obs_str, preset=preset,
                            token_fn=lambda s: tok_len(s.encode("utf-8")),
                        )
                        try_add(rows_compact, c_compact, q_compact, lang, p_chat + ans_str + "<|end|>", obj_name, meta, expect_tool_json=True)

                # 2.3 Recovery Loops (4 realistic failure modes)
                if c_recov[lang] < q_recov[lang]:
                    act_search = json.dumps({"tool": "search", "query": sym}, ensure_ascii=False)
                    act_read = json.dumps({"tool": "read", "path": path, "start": h0["start"], "end": h0["end"]}, ensure_ascii=False)
                    act_edit = json.dumps({"tool": "edit", "path": path, "old": before, "new": after}, ensure_ascii=False)

                    rec_candidates = []
                    # A) Empty search recovery
                    bad_q = Path(path).stem + "_unused_ref"
                    rec_s_obs = compact_search([], query=bad_q) + " Try a concrete identifier from the ticket."
                    rec_candidates.append(("recovery_search", WorkingState(repo=repo, ticket=issue_short), rec_s_obs, act_search))

                    # B) Failing test recovery
                    if f2p:
                        rec_t_obs = (
                            make_test_fail_error(lang, path, h0["start"], f2p, sym)
                            + f"\nRead {path} (L{h0['start']}-L{h0['end']}/~{total_hint}):\n{before}"
                        )
                        st_rt = WorkingState(
                            repo=repo, ticket=issue_short, found_paths=[path],
                            inspected=[f"{path}:L{h0['start']}-L{h0['end']}"],
                            last_test=f"FAIL {f2p[:80]}",
                        )
                        rec_candidates.append(("recovery_edit_test_fail", st_rt, rec_t_obs, act_edit))

                    # C) Typecheck / compiler error recovery
                    rec_tc_obs = (
                        make_typecheck_error(lang, path, h0["start"], sym)
                        + f"\nRead {path} (L{h0['start']}-L{h0['end']}/~{total_hint}):\n{before}"
                    )
                    st_rtc = WorkingState(
                        repo=repo, ticket=issue_short, found_paths=[path],
                        inspected=[f"{path}:L{h0['start']}-L{h0['end']}"],
                        last_test="FAIL typecheck",
                    )
                    rec_candidates.append(("recovery_edit_typecheck", st_rtc, rec_tc_obs, act_edit))

                    # D) Oversized read auto-compacted to outline -> ranged read
                    rec_ov_obs = f"File {path} exceeds 80 lines; auto-compacted to outline. Request an exact line span.\n{outline_txt}"
                    st_rov = WorkingState(repo=repo, ticket=issue_short, found_paths=[path], inspected=[f"{path}:outline"])
                    rec_candidates.append(("recovery_read_too_large", st_rov, rec_ov_obs, act_read))

                    # Emit 2 recovery modes per ticket (rotated deterministically) for diversity
                    pick_start = hval % len(rec_candidates)
                    for offset in range(min(2, len(rec_candidates))):
                        obj_name, st_obj, obs_str, ans_str = rec_candidates[(pick_start + offset) % len(rec_candidates)]
                        if c_recov[lang] >= q_recov[lang]:
                            break
                        p_chat, _ = render_step_prompt(
                            st_obj, obs_str, preset=preset,
                            token_fn=lambda s: tok_len(s.encode("utf-8")),
                        )
                        try_add(rows_recov, c_recov, q_recov, lang, p_chat + ans_str + "<|end|>", obj_name, meta, expect_tool_json=True)

                # 2.4 File Disambiguation (shuffled 4-5 sibling/test/mock/types hits)
                if c_disambig[lang] < q_disambig[lang] and len(cands_rot) >= 3:
                    dis_items = []
                    for idx_c, fp in enumerate(cands_rot):
                        is_test = bool(TEST_PATH_RE.search(fp)) or ".stories." in fp or "mock" in fp.lower()
                        snip = f"test/fixture referencing {sym}" if is_test else (h0["head"] or f"implementation of {sym}")
                        dis_items.append({
                            "path": fp,
                            "line": h0["start"] if fp == path else (10 + idx_c * 7),
                            "snippet": snip[:75],
                        })
                    dis_obs = compact_search(dis_items, query=sym)
                    st_dis = WorkingState(repo=repo, ticket=issue_short, found_paths=cands_rot)
                    act_dis = json.dumps({"tool": "outline", "path": path}, ensure_ascii=False)
                    p_chat, _ = render_step_prompt(
                        st_dis, dis_obs, preset=preset,
                        token_fn=lambda s: tok_len(s.encode("utf-8")),
                    )
                    try_add(rows_disambig, c_disambig, q_disambig, lang, p_chat + act_dis + "<|end|>", "v71_file_disambig", meta, expect_tool_json=True)

        print(
            f"  after {pfile.name} ({time.time()-t_src:.1f}s): "
            f"ticket={dict(c_ticket)} compact={dict(c_compact)} recov={dict(c_recov)} disambig={dict(c_disambig)}",
            flush=True,
        )

    # Supplement TSX with disjoint synthetic multi-file React UI-rule chains if TSX quotas remain open
    tsx_gap = (
        max(0, q_compact["tsx"] - c_compact["tsx"])
        + max(0, q_recov["tsx"] - c_recov["tsx"])
        + max(0, q_disambig["tsx"] - c_disambig["tsx"])
    )
    if tsx_gap > 0:
        s_comp, s_rec, s_dis = build_synth_tsx_ui_train_rows(tok_len, blocked_q, seen_text, max_rows=min(1800, tsx_gap))
        for r in s_comp:
            if c_compact["tsx"] < q_compact["tsx"]:
                rows_compact.append(r)
                c_compact["tsx"] += 1
        for r in s_rec:
            if c_recov["tsx"] < q_recov["tsx"]:
                rows_recov.append(r)
                c_recov["tsx"] += 1
        for r in s_dis:
            if c_disambig["tsx"] < q_disambig["tsx"]:
                rows_disambig.append(r)
                c_disambig["tsx"] += 1
        print(f"  after disjoint TSX UI-rule synth: compact={dict(c_compact)} recov={dict(c_recov)} disambig={dict(c_disambig)}")

    # Write outputs atomically
    out_files = {
        "v71_ticket_edit_train.jsonl": rows_ticket,
        "v71_compacted_steps_train.jsonl": rows_compact,
        "v71_recovery_loops_train.jsonl": rows_recov,
        "v71_file_disambig_train.jsonl": rows_disambig,
    }
    manifest = {
        "version": "v7.1_tahap2_sft_staging",
        "note": "Staged in data/code11_post/sft/ without mutating sealed v7.0 sft_train_data/. Merged atomically in Tahap 4.",
        "files": {},
        "totals": {
            "rows": 0,
            "tokens_1ep": 0,
            "by_code_lang": Counter(),
            "by_len_tier": Counter(),
            "by_objective": Counter(),
        },
        "audit": {
            "zero_xml_function_tags": True,
            "zero_carriage_returns": True,
            "zero_eval_prompt_leaks": True,
            "zero_eval_repo_leaks": True,
            "zero_v70_duplicates": True,
            "max_tok_bpe": 0,
        },
    }

    for fname, rlist in out_files.items():
        fpath = OUT / "sft" / fname
        write_jsonl_atomic(fpath, rlist)
        langs = Counter(r["code_lang"] for r in rlist)
        tiers = Counter(r["len_tier"] for r in rlist)
        objs = Counter(r["objective"] for r in rlist)
        toks = sum(r["tok_bpe"] for r in rlist)
        max_tb = max((r["tok_bpe"] for r in rlist), default=0)
        manifest["files"][fname] = {
            "rows": len(rlist),
            "tokens_1ep": toks,
            "max_tok_bpe": max_tb,
            "sha256": sha256_file(fpath),
            "by_code_lang": dict(langs),
            "by_len_tier": dict(tiers),
            "by_objective": dict(objs),
        }
        manifest["totals"]["rows"] += len(rlist)
        manifest["totals"]["tokens_1ep"] += toks
        manifest["totals"]["by_code_lang"].update(langs)
        manifest["totals"]["by_len_tier"].update(tiers)
        manifest["totals"]["by_objective"].update(objs)
        manifest["audit"]["max_tok_bpe"] = max(manifest["audit"]["max_tok_bpe"], max_tb)

    manifest["totals"]["by_code_lang"] = dict(manifest["totals"]["by_code_lang"])
    manifest["totals"]["by_len_tier"] = dict(manifest["totals"]["by_len_tier"])
    manifest["totals"]["by_objective"] = dict(manifest["totals"]["by_objective"])

    write_json_atomic(OUT / "sft/v71_sft_manifest.json", manifest)

    print(f"\n[Tahap 2 COMPLETE in {time.time()-t0:.1f}s]")
    print(f"  TOTAL staged SFT rows: {manifest['totals']['rows']:,} ({manifest['totals']['tokens_1ep']:,} BPE tokens, max={manifest['audit']['max_tok_bpe']})")
    print(f"  by_code_lang : {manifest['totals']['by_code_lang']}")
    print(f"  by_len_tier  : {manifest['totals']['by_len_tier']}")
    print(f"  by_objective : {manifest['totals']['by_objective']}")


if __name__ == "__main__":
    main()
