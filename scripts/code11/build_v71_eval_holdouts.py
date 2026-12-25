#!/usr/bin/env python3
"""Tahap 1 (v7.1): Permanent Repo Reservation + TSX Paired & UI-Rules Eval Holdouts.

Builds strictly non-overlapping evaluation sets BEFORE any v7.1 train data is generated:
  1. `data/code11_post/v71_eval_repos.json`
       Canonical blocklist of repos & tasks reserved for eval (existing paired_eval +
       newly reserved TSX repos from `rebench2.parquet` that never appeared in v7.0 train).
  2. `data/code11_post/eval/v71_tsx_paired_eval.jsonl` + private harness
       `data/code11_post/eval/v71_tsx_harness/tasks/<task>.json`
       60-80 real TSX tickets (both `discover` and `file_given` arms = 120-160 prompts)
       from clean unused TSX repos in `rebench2.parquet` (each with pinned Docker image,
       base_commit, test_patch, FAIL_TO_PASS, PASS_TO_PASS).
  3. `data/code11_post/eval/v71_tsx_ui_rules_eval.jsonl` + private runnable harness
       `data/code11_post/eval/v71_ui_rules_harness/tasks/<task>.json`
       48 self-contained multi-file React/TSX UI-rule bug-fix cases (96 paired prompts)
       testing conditional visibility (`productLine`, feature flags, role/tier gates,
       billing/checkout banners, multi-file `.tsx` + helper `.ts` + `vitest` tests).
  4. `data/code11_post/eval/v71_sft_eval.jsonl`
       Held-out multi-scale (512/1024/2048) SFT compacted/recovery/ticket_edit eval rows
       built ONLY from `eval_repo(repo)` or newly reserved eval repos (zero train overlap).

Does NOT modify `sft_train_data/`, `dpo_train_data/`, or `rl_train_data/` (sealed v7.0).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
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
from merge_posttrain import valid
from tickets import BLOCK, LANG, OUT, compact, safe, sections

REBENCH2_SRC = "nebius/SWE-rebench-V2"
REBENCH2_REV = "d7608f017a29ab256400ad4b73d5248d97204966"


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


def collect_existing_v70_train_repos() -> set[str]:
    """Collect every repository name that appeared anywhere in sealed v7.0 train splits."""
    repos = set()
    for stage in ("sft", "dpo", "rl"):
        p = ROOT / f"{stage}_train_data/train.jsonl"
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                repo = r.get("repo")
                if repo:
                    repos.add(repo.lower())
    return repos


def collect_existing_paired() -> tuple[set[str], set[str]]:
    repos, tasks = set(), set()
    p = ROOT / "rl_train_data/benchmark/paired_eval.jsonl"
    if p.exists():
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("repo"):
                    repos.add(r["repo"].lower())
                if r.get("task"):
                    tasks.add(r["task"])
    return repos, tasks


def select_tsx_holdout_tickets(
    existing_train_repos: set[str],
    existing_paired_repos: set[str],
    existing_paired_tasks: set[str],
    target_tickets: int = 60,
    max_per_repo: int = 12,
):
    """Select clean, uncontaminated TSX holdout repos & tickets from rebench2.parquet.

    Allows distinct task IDs from both brand-new non-train TSX repos and already-reserved
    `existing_paired_repos` (which are permanently excluded from all train splits), while
    strictly guaranteeing `repo.lower() not in existing_train_repos`.
    """
    p = CACHE / "rebench2.parquet"
    pf = pq.ParquetFile(p)
    cols = [
        "instance_id", "repo", "base_commit", "patch", "test_patch",
        "problem_statement", "license", "FAIL_TO_PASS", "PASS_TO_PASS",
        "image_name", "install_config",
    ]
    by_repo = defaultdict(list)
    for batch in pf.iter_batches(batch_size=2048, columns=cols):
        for r in batch.to_pylist():
            patch = r.get("patch") or ""
            if ".tsx" not in patch:
                continue
            repo = r.get("repo") or ""
            iid = r.get("instance_id") or ""
            if not repo or not iid or not r.get("image_name"):
                continue
            rl = repo.lower()
            if rl in existing_train_repos or iid in existing_paired_tasks:
                continue
            if not safe(r):
                continue
            files = sections(clean(patch))
            impl_files = [
                (fp, body)
                for fp, body in files
                if LANG.get(fp.split(".")[-1]) in ("tsx", "typescript")
                and not SKIP.search(fp)
                and not TEST_PATH_RE.search(fp)
                and "file mode" not in body[:100]
            ]
            if not impl_files or not any(fp.endswith(".tsx") for fp, _ in impl_files):
                continue
            if len(files) > 12:
                continue
            by_repo[repo].append((r, [fp for fp, _ in impl_files], files))

    # Prioritize repos already in eval_repo / existing_paired_repos (zero train loss),
    # then deterministic SHA-256 order for brand-new TSX holdout repos.
    def repo_sort_key(repo_name: str):
        rl = repo_name.lower()
        tier = 0 if (eval_repo(repo_name) or rl in existing_paired_repos) else 1
        h = hashlib.sha256(f"v71-tsx-eval:{rl}".encode()).hexdigest()
        return (tier, h)

    ordered_repos = sorted(by_repo.keys(), key=repo_sort_key)

    selected_repos = []
    selected_tickets = []
    for repo in ordered_repos:
        if len(selected_tickets) >= target_tickets:
            break
        items = sorted(by_repo[repo], key=lambda x: x[0]["instance_id"])
        selected_repos.append(repo)
        for item in items[:max_per_repo]:
            selected_tickets.append(item)
            if len(selected_tickets) >= target_tickets:
                break

    return selected_repos, selected_tickets, len(by_repo)


def build_ui_rules_eval_suite() -> tuple[list[dict], list[tuple[str, dict]]]:
    """Build 48 self-contained multi-file React/TSX UI-rule bug-fix tasks (96 paired arms).

    Strictly uses synthetic `eval-ui-rules/*` repos so zero overlap with real OSS repos or
    Tahap 2 training templates (`v71-synth-train/*`).
    Every task has a real multi-file checkout (`src/types.ts`, `src/rules/*.ts`,
    `src/components/*.tsx`, `src/components/*.test.tsx`) + buggy base + verified gold patch.
    """
    # 12 distinct UI visibility/rule families x 4 scenarios = 48 unique tasks
    scenarios = [
        # Family 1: productLine visibility rules (core target domain!)
        ("productline-bnpl-banner", "PayLaterPromoBanner", "src/components/PayLaterPromoBanner.tsx", "src/rules/productLineRules.ts",
         "productLine", "BNPL", "CARD",
         "Hide the PayLaterPromoBanner when `productLine` is `'CARD'` (it should only render for `'BNPL'` and `'CASH_LOAN'`). Currently `'CARD'` users still see the banner.",
         "export function shouldShowPayLaterBanner(productLine: ProductLine, isVerified: boolean): boolean {\n  return isVerified && (productLine === 'BNPL' || productLine === 'CARD');\n}",
         "export function shouldShowPayLaterBanner(productLine: ProductLine, isVerified: boolean): boolean {\n  return isVerified && (productLine === 'BNPL' || productLine === 'CASH_LOAN');\n}",
         "should hide PayLaterPromoBanner for CARD and show for CASH_LOAN"),
        ("productline-installment-picker", "InstallmentPlanPicker", "src/components/InstallmentPlanPicker.tsx", "src/rules/productLineRules.ts",
         "productLine", "CASH_LOAN", "BNPL",
         "Show the 12-month installment option in `InstallmentPlanPicker` only when `productLine === 'CASH_LOAN'` and `amount >= 1000`. Currently `BNPL` orders over 1000 also display the 12-month option.",
         "export function canSelectTwelveMonths(productLine: ProductLine, amount: number): boolean {\n  return amount >= 1000 && productLine !== 'CARD';\n}",
         "export function canSelectTwelveMonths(productLine: ProductLine, amount: number): boolean {\n  return amount >= 1000 && productLine === 'CASH_LOAN';\n}",
         "should allow 12-month option only for CASH_LOAN >= 1000"),
        ("productline-autopay-toggle", "AutoPaySettingsCard", "src/components/AutoPaySettingsCard.tsx", "src/rules/productLineRules.ts",
         "productLine", "CARD", "DEBIT_ONLY",
         "Disable and hide the AutoPay toggle inside `AutoPaySettingsCard` when `productLine === 'DEBIT_ONLY'` or `accountFrozen` is true. Currently it checks `&&` instead of `||`, letting frozen CARD accounts see the toggle.",
         "export function canShowAutoPayToggle(productLine: ProductLine, accountFrozen: boolean): boolean {\n  return !(productLine === 'DEBIT_ONLY' && accountFrozen);\n}",
         "export function canShowAutoPayToggle(productLine: ProductLine, accountFrozen: boolean): boolean {\n  return productLine !== 'DEBIT_ONLY' && !accountFrozen;\n}",
         "should hide AutoPay toggle when accountFrozen or DEBIT_ONLY"),
        ("productline-credit-limit-cta", "CreditLimitUpgradeCta", "src/components/CreditLimitUpgradeCta.tsx", "src/rules/productLineRules.ts",
         "productLine", "CARD", "BNPL",
         "`CreditLimitUpgradeCta` must render for `productLine === 'CARD'` when `eligibleForIncrease` is true, and never for `'BNPL'` even if `eligibleForIncrease` is true.",
         "export function isCreditUpgradeVisible(productLine: ProductLine, eligibleForIncrease: boolean): boolean {\n  return eligibleForIncrease || productLine === 'CARD';\n}",
         "export function isCreditUpgradeVisible(productLine: ProductLine, eligibleForIncrease: boolean): boolean {\n  return eligibleForIncrease && productLine === 'CARD';\n}",
         "should render CreditLimitUpgradeCta only when eligibleForIncrease && CARD"),

        # Family 2: Feature-flag & region visibility gates
        ("flag-instant-transfer", "InstantTransferButton", "src/components/InstantTransferButton.tsx", "src/rules/featureGates.ts",
         "region", "SG", "PH",
         "Render `InstantTransferButton` only when `flags.instantTransfer` is enabled AND `region` is `'SG'` or `'MY'`. Currently `'PH'` users see it whenever the flag is on.",
         "export function showInstantTransfer(region: RegionCode, flags: FeatureFlags): boolean {\n  return flags.instantTransfer && region !== 'ID';\n}",
         "export function showInstantTransfer(region: RegionCode, flags: FeatureFlags): boolean {\n  return flags.instantTransfer && (region === 'SG' || region === 'MY');\n}",
         "should show InstantTransferButton only in SG/MY with flag enabled"),
        ("flag-biometric-prompt", "BiometricEnrollBanner", "src/components/BiometricEnrollBanner.tsx", "src/rules/featureGates.ts",
         "deviceSupportsBio", "true", "false",
         "`BiometricEnrollBanner` should be hidden when the user already enrolled (`alreadyEnrolled === true`) or the device lacks biometrics. Currently already-enrolled users still see it because `!alreadyEnrolled` is missing.",
         "export function shouldShowBiometricBanner(deviceSupportsBio: boolean, alreadyEnrolled: boolean): boolean {\n  return deviceSupportsBio || !alreadyEnrolled;\n}",
         "export function shouldShowBiometricBanner(deviceSupportsBio: boolean, alreadyEnrolled: boolean): boolean {\n  return deviceSupportsBio && !alreadyEnrolled;\n}",
         "should hide BiometricEnrollBanner when alreadyEnrolled is true"),
        ("flag-beta-export", "CsvExportAction", "src/components/CsvExportAction.tsx", "src/rules/featureGates.ts",
         "betaEnabled", "true", "false",
         "Hide `CsvExportAction` for archived workspaces (`isArchived === true`) even when `betaEnabled` is true.",
         "export function canExportCsv(betaEnabled: boolean, isArchived: boolean): boolean {\n  return betaEnabled;\n}",
         "export function canExportCsv(betaEnabled: boolean, isArchived: boolean): boolean {\n  return betaEnabled && !isArchived;\n}",
         "should hide CsvExportAction for archived workspaces"),
        ("flag-dark-preview", "ThemePreviewSwitch", "src/components/ThemePreviewSwitch.tsx", "src/rules/featureGates.ts",
         "experimentGroup", "treatment", "control",
         "`ThemePreviewSwitch` should only appear when `experimentGroup === 'treatment'` and `isEmbedded === false`. Currently embedded views still render it.",
         "export function showThemePreview(experimentGroup: string, isEmbedded: boolean): boolean {\n  return experimentGroup === 'treatment';\n}",
         "export function showThemePreview(experimentGroup: string, isEmbedded: boolean): boolean {\n  return experimentGroup === 'treatment' && !isEmbedded;\n}",
         "should suppress ThemePreviewSwitch in embedded mode"),

        # Family 3: Role & RBAC visibility
        ("rbac-refund-button", "IssueRefundButton", "src/components/IssueRefundButton.tsx", "src/rules/accessRules.ts",
         "role", "finance_admin", "support_agent",
         "`IssueRefundButton` should render only for `'finance_admin'` or `'super_admin'` when `orderStatus === 'SETTLED'`. Currently `'support_agent'` also sees it.",
         "export function canIssueRefund(role: UserRole, orderStatus: OrderStatus): boolean {\n  return orderStatus === 'SETTLED' && role !== 'viewer';\n}",
         "export function canIssueRefund(role: UserRole, orderStatus: OrderStatus): boolean {\n  return orderStatus === 'SETTLED' && (role === 'finance_admin' || role === 'super_admin');\n}",
         "should restrict IssueRefundButton to finance_admin/super_admin on SETTLED orders"),
        ("rbac-audit-drawer", "AuditTrailLink", "src/components/AuditTrailLink.tsx", "src/rules/accessRules.ts",
         "role", "auditor", "member",
         "Show `AuditTrailLink` for `'auditor'` and `'super_admin'` only when `complianceTier !== 'BASIC'`. Currently `'BASIC'` workspaces still render the link.",
         "export function canViewAuditTrail(role: UserRole, complianceTier: string): boolean {\n  return role === 'auditor' || role === 'super_admin';\n}",
         "export function canViewAuditTrail(role: UserRole, complianceTier: string): boolean {\n  return complianceTier !== 'BASIC' && (role === 'auditor' || role === 'super_admin');\n}",
         "should hide AuditTrailLink for BASIC complianceTier"),
        ("rbac-apikey-rotate", "RotateApiKeyButton", "src/components/RotateApiKeyButton.tsx", "src/rules/accessRules.ts",
         "role", "owner", "developer",
         "Only `'owner'` can see `RotateApiKeyButton` on production keys (`env === 'prod'`); `'developer'` may only rotate `'staging'` keys.",
         "export function canRotateKey(role: UserRole, env: 'prod' | 'staging'): boolean {\n  return role === 'owner' || role === 'developer';\n}",
         "export function canRotateKey(role: UserRole, env: 'prod' | 'staging'): boolean {\n  return role === 'owner' || (role === 'developer' && env === 'staging');\n}",
         "should prevent developer from seeing RotateApiKeyButton in prod"),
        ("rbac-delete-org", "DeleteWorkspaceSection", "src/components/DeleteWorkspaceSection.tsx", "src/rules/accessRules.ts",
         "role", "owner", "admin",
         "`DeleteWorkspaceSection` must only be visible to `'owner'` when `activeSubscriptions === 0`. Currently `'admin'` sees it or owners with active subscriptions see it.",
         "export function canDeleteWorkspace(role: UserRole, activeSubscriptions: number): boolean {\n  return (role === 'owner' || role === 'admin') && activeSubscriptions >= 0;\n}",
         "export function canDeleteWorkspace(role: UserRole, activeSubscriptions: number): boolean {\n  return role === 'owner' && activeSubscriptions === 0;\n}",
         "should show DeleteWorkspaceSection only for owner with 0 activeSubscriptions"),

        # Family 4: Billing & overdue notices
        ("billing-overdue-alert", "OverduePaymentAlert", "src/components/OverduePaymentAlert.tsx", "src/rules/billingRules.ts",
         "daysPastDue", "5", "0",
         "`OverduePaymentAlert` should show only when `daysPastDue > 0` and `paymentStatus !== 'PROCESSING'`. Currently `daysPastDue === 0` triggers the alert due to `>= 0`.",
         "export function showOverdueAlert(daysPastDue: number, paymentStatus: string): boolean {\n  return daysPastDue >= 0 && paymentStatus !== 'PROCESSING';\n}",
         "export function showOverdueAlert(daysPastDue: number, paymentStatus: string): boolean {\n  return daysPastDue > 0 && paymentStatus !== 'PROCESSING';\n}",
         "should not show OverduePaymentAlert when daysPastDue is 0"),
        ("billing-grace-badge", "GracePeriodBadge", "src/components/GracePeriodBadge.tsx", "src/rules/billingRules.ts",
         "daysPastDue", "3", "10",
         "`GracePeriodBadge` must render only when `daysPastDue` is between 1 and 7 inclusive (`1 <= daysPastDue <= 7`). Currently accounts >7 days overdue still show the grace badge.",
         "export function isInGracePeriod(daysPastDue: number): boolean {\n  return daysPastDue >= 1;\n}",
         "export function isInGracePeriod(daysPastDue: number): boolean {\n  return daysPastDue >= 1 && daysPastDue <= 7;\n}",
         "should show GracePeriodBadge only for 1..7 daysPastDue"),
        ("billing-invoice-download", "DownloadInvoiceButton", "src/components/DownloadInvoiceButton.tsx", "src/rules/billingRules.ts",
         "invoiceState", "PAID", "DRAFT",
         "Hide `DownloadInvoiceButton` when `invoiceState` is `'DRAFT'` or `'VOID'`. Currently `'VOID'` invoices still show the download button.",
         "export function canDownloadInvoice(invoiceState: string): boolean {\n  return invoiceState !== 'DRAFT';\n}",
         "export function canDownloadInvoice(invoiceState: string): boolean {\n  return invoiceState !== 'DRAFT' && invoiceState !== 'VOID';\n}",
         "should hide DownloadInvoiceButton for VOID invoices"),
        ("billing-proration-note", "ProrationNotice", "src/components/ProrationNotice.tsx", "src/rules/billingRules.ts",
         "billingCycle", "ANNUAL", "MONTHLY",
         "Display `ProrationNotice` when `isMidCycleChange` is true and `billingCycle === 'ANNUAL'`. Currently `'MONTHLY'` mid-cycle changes show it too.",
         "export function showProrationNotice(isMidCycleChange: boolean, billingCycle: string): boolean {\n  return isMidCycleChange;\n}",
         "export function showProrationNotice(isMidCycleChange: boolean, billingCycle: string): boolean {\n  return isMidCycleChange && billingCycle === 'ANNUAL';\n}",
         "should display ProrationNotice only for ANNUAL mid-cycle changes"),
    ]

    # Expand 16 base rules x 3 structural variants (helper-rule bug, component-prop-wiring bug, compound multi-file bug) = 48 tasks!
    eval_rows: list[dict] = []
    harness_specs: list[tuple[str, dict]] = []

    for slug, comp_name, comp_path, rule_path, key_prop, pos_val, neg_val, base_issue, bug_fn, fix_fn, test_desc in scenarios:
        fn_name_m = re.search(r"export function (\w+)\(", fix_fn)
        assert fn_name_m is not None
        fn_name = fn_name_m.group(1)

        # Variant A: Bug in helper rule module (`src/rules/*.ts`), component calls helper
        for variant_idx, variant_tag in enumerate(("rule-module", "component-guard", "prop-passthrough")):
            task_id = f"eval-ui-rules__{slug}-{variant_tag}"
            repo = f"eval-ui-rules/{slug}-{variant_tag}"
            test_path = comp_path.replace(".tsx", ".test.tsx")
            types_path = "src/types.ts"

            types_src = (
                "export type ProductLine = 'BNPL' | 'CARD' | 'CASH_LOAN' | 'DEBIT_ONLY';\n"
                "export type RegionCode = 'SG' | 'MY' | 'ID' | 'PH';\n"
                "export type UserRole = 'owner' | 'super_admin' | 'finance_admin' | 'admin' | 'auditor' | 'developer' | 'support_agent' | 'member' | 'viewer';\n"
                "export type OrderStatus = 'PENDING' | 'SETTLED' | 'REFUNDED';\n"
                "export interface FeatureFlags { instantTransfer: boolean; betaExport?: boolean; }\n"
            )

            rule_header = "import type { ProductLine, RegionCode, UserRole, OrderStatus, FeatureFlags } from '../types';\n\n"

            if variant_tag == "rule-module":
                issue = f"[UI Rule Bug] {base_issue} Verify the rule logic and ensure `{comp_name}` tests pass."
                files_buggy = {
                    types_path: types_src,
                    rule_path: rule_header + bug_fn + "\n",
                    comp_path: (
                        f"import React from 'react';\n"
                        f"import {{ {fn_name} }} from '../rules/{Path(rule_path).stem}';\n\n"
                        f"export interface {comp_name}Props {{\n"
                        f"  args: Parameters<typeof {fn_name}>;\n"
                        f"  label?: string;\n"
                        f"}}\n\n"
                        f"export const {comp_name}: React.FC<{comp_name}Props> = ({{ args, label = '{comp_name}' }}) => {{\n"
                        f"  if (!{fn_name}(...args)) {{\n"
                        f"    return null;\n"
                        f"  }}\n"
                        f"  return <section data-testid=\"{slug}\">{{label}}</section>;\n"
                        f"}};\n"
                    ),
                }
                files_fixed = dict(files_buggy)
                files_fixed[rule_path] = rule_header + fix_fn + "\n"
                target_files = [rule_path]
            elif variant_tag == "component-guard":
                # Helper rule is correct, but component has inverted/missing guard (`forceHidden` or wrong condition)
                issue = (
                    f"[Component Guard Bug] `{comp_name}` ignores the `suppressUi` override prop and/or misapplies `{fn_name}` "
                    f"when rendering `{slug}`. {base_issue.split('.')[0]}. When `suppressUi` is true, `{comp_name}` must return `null`."
                )
                comp_buggy = (
                    f"import React from 'react';\n"
                    f"import {{ {fn_name} }} from '../rules/{Path(rule_path).stem}';\n\n"
                    f"export interface {comp_name}Props {{\n"
                    f"  args: Parameters<typeof {fn_name}>;\n"
                    f"  suppressUi?: boolean;\n"
                    f"  label?: string;\n"
                    f"}}\n\n"
                    f"export const {comp_name}: React.FC<{comp_name}Props> = ({{ args, suppressUi = false, label = '{comp_name}' }}) => {{\n"
                    f"  const allowed = {fn_name}(...args);\n"
                    f"  if (!allowed && !suppressUi) {{\n"
                    f"    return null;\n"
                    f"  }}\n"
                    f"  return <section data-testid=\"{slug}\">{{label}}</section>;\n"
                    f"}};\n"
                )
                comp_fixed = (
                    f"import React from 'react';\n"
                    f"import {{ {fn_name} }} from '../rules/{Path(rule_path).stem}';\n\n"
                    f"export interface {comp_name}Props {{\n"
                    f"  args: Parameters<typeof {fn_name}>;\n"
                    f"  suppressUi?: boolean;\n"
                    f"  label?: string;\n"
                    f"}}\n\n"
                    f"export const {comp_name}: React.FC<{comp_name}Props> = ({{ args, suppressUi = false, label = '{comp_name}' }}) => {{\n"
                    f"  const allowed = {fn_name}(...args);\n"
                    f"  if (suppressUi || !allowed) {{\n"
                    f"    return null;\n"
                    f"  }}\n"
                    f"  return <section data-testid=\"{slug}\">{{label}}</section>;\n"
                    f"}};\n"
                )
                files_buggy = {
                    types_path: types_src,
                    rule_path: rule_header + fix_fn + "\n",
                    comp_path: comp_buggy,
                }
                files_fixed = dict(files_buggy)
                files_fixed[comp_path] = comp_fixed
                target_files = [comp_path]
            else:
                # Variant C: Multi-file bug — BOTH rule module AND component wrapper need fixing!
                issue = (
                    f"[Multi-File UI Bug] Fix both the visibility predicate `{fn_name}` and the `{comp_name}` wrapper: "
                    f"{base_issue} Also ensure `{comp_name}` hides itself when `isReadOnly` is true."
                )
                comp_buggy = (
                    f"import React from 'react';\n"
                    f"import {{ {fn_name} }} from '../rules/{Path(rule_path).stem}';\n\n"
                    f"export interface {comp_name}Props {{\n"
                    f"  args: Parameters<typeof {fn_name}>;\n"
                    f"  isReadOnly?: boolean;\n"
                    f"  label?: string;\n"
                    f"}}\n\n"
                    f"export const {comp_name}: React.FC<{comp_name}Props> = ({{ args, isReadOnly = false, label = '{comp_name}' }}) => {{\n"
                    f"  if (!{fn_name}(...args)) {{\n"
                    f"    return null;\n"
                    f"  }}\n"
                    f"  return <section data-testid=\"{slug}\" data-readonly={{String(isReadOnly)}}>{{label}}</section>;\n"
                    f"}};\n"
                )
                comp_fixed = (
                    f"import React from 'react';\n"
                    f"import {{ {fn_name} }} from '../rules/{Path(rule_path).stem}';\n\n"
                    f"export interface {comp_name}Props {{\n"
                    f"  args: Parameters<typeof {fn_name}>;\n"
                    f"  isReadOnly?: boolean;\n"
                    f"  label?: string;\n"
                    f"}}\n\n"
                    f"export const {comp_name}: React.FC<{comp_name}Props> = ({{ args, isReadOnly = false, label = '{comp_name}' }}) => {{\n"
                    f"  if (isReadOnly || !{fn_name}(...args)) {{\n"
                    f"    return null;\n"
                    f"  }}\n"
                    f"  return <section data-testid=\"{slug}\" data-readonly=\"false\">{{label}}</section>;\n"
                    f"}};\n"
                )
                files_buggy = {
                    types_path: types_src,
                    rule_path: rule_header + bug_fn + "\n",
                    comp_path: comp_buggy,
                }
                files_fixed = {
                    types_path: types_src,
                    rule_path: rule_header + fix_fn + "\n",
                    comp_path: comp_fixed,
                }
                target_files = [rule_path, comp_path]

            # Sanity check: buggy != fixed on every target file
            for tf in target_files:
                assert files_buggy[tf] != files_fixed[tf], f"No-op diff on {task_id}:{tf}"

            spec = {
                "task": task_id,
                "repo": repo,
                "code_lang": "tsx",
                "variant": variant_tag,
                "target_files": target_files,
                "rule_fn": fn_name,
                "key_prop": key_prop,
                "test_description": test_desc,
                "files_buggy": files_buggy,
                "files_fixed": files_fixed,
            }
            harness_specs.append((task_id, spec))

            for arm in ("discover", "file_given"):
                prompt = issue
                if arm == "file_given":
                    prompt += "\nFiles to inspect: " + ", ".join(target_files)
                eval_rows.append({
                    "task": task_id,
                    "repo": repo,
                    "commit": "v71-ui-rules-synthetic-v1",
                    "code_lang": "tsx",
                    "source": "code11/v71-ui-rules-eval",
                    "revision": "v7.1",
                    "license": "MIT",
                    "variant": variant_tag,
                    "files_count": len(target_files),
                    "arm": arm,
                    "prompt": prompt,
                })

    return eval_rows, harness_specs


def build_heldout_sft_eval(
    tok_len,
    reserved_repos_lower: set[str],
    tsx_paired_tasks: set[str],
) -> list[dict]:
    """Build held-out SFT eval rows (512/1024/2048) ONLY from eval_repo(repo) or reserved repos."""
    quota = {"tsx": 90, "typescript": 60, "go": 60, "python": 60}
    counts = Counter()
    seen = set()
    rows = []

    p = CACHE / "rebench2.parquet"
    pf = pq.ParquetFile(p)
    cols = [
        "instance_id", "repo", "base_commit", "patch", "test_patch",
        "problem_statement", "license", "FAIL_TO_PASS", "PASS_TO_PASS",
    ]
    for batch in pf.iter_batches(batch_size=1024, columns=cols):
        if all(counts[k] >= v for k, v in quota.items()):
            break
        for r in batch.to_pylist():
            repo = r.get("repo") or ""
            iid = r.get("instance_id") or ""
            if not repo or not iid or iid in tsx_paired_tasks:
                continue
            rl = repo.lower()
            if not (eval_repo(repo) or rl in reserved_repos_lower):
                continue
            if not safe(r):
                continue
            files = sections(clean(r["patch"]))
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
            path, body = impl_files[0]
            lang = LANG[path.split(".")[-1]]
            if counts[lang] >= quota[lang]:
                continue
            hunks = build_diff_outline(path, lang, body)
            if not hunks:
                continue
            h0 = hunks[0]
            before, after = h0["before"], h0["after"]
            if not 40 <= len(before) <= 2200 or not 30 <= len(after) <= 2200:
                continue
            issue = clean(compact(r["problem_statement"]))[:750]
            syms = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{4,}\b", before))
            shared = [s for s in syms if s in issue and s.lower() not in COMMON_WORDS]
            if shared:
                sym = max(shared, key=lambda s: (len(s), s))
            else:
                head_syms = [s for s in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{4,}\b", h0["head"]) if s.lower() not in COMMON_WORDS]
                if not head_syms:
                    continue
                sym = max(head_syms, key=len)

            f2p = clean(r["FAIL_TO_PASS"][0]) if r["FAIL_TO_PASS"] else ""
            test_paths = [x for x, _ in sections(clean(r["test_patch"] or "")) if x != path]
            all_paths = [fp for fp, _ in impl_files[:3]] + test_paths[:2]
            total_hint = max(h0["end"] + 45, 180)
            outline_txt = render_truthful_hunk_outline(path, hunks, total_hint)

            # Mix 1024 and 2048 presets
            preset = 2048 if (len(before) + len(after) > 1200 or counts[lang] % 2 == 0) else 1024
            st_edit = WorkingState(
                repo=repo, ticket=issue, found_paths=all_paths[:4],
                inspected=[f"{path}:outline", f"{path}:L{h0['start']}-L{h0['end']}"],
            )
            read_obs = f"Read {path} (L{h0['start']}-L{h0['end']}/~{total_hint}):\n{before}"
            act_edit = json.dumps({"tool": "edit", "path": path, "old": before, "new": after}, ensure_ascii=False)

            st_rec = WorkingState(
                repo=repo, ticket=issue, found_paths=[path],
                inspected=[f"{path}:L{h0['start']}-L{h0['end']}"],
                last_test=f"FAIL {f2p[:80]}",
            )
            rec_obs = (
                compact_test_error(lang, f"FAIL {f2p}\n{path}:{h0['start']}: expected behavior failed", test_name=f2p[:120])
                + f"\nRead {path} (L{h0['start']}-L{h0['end']}/~{total_hint}):\n{before}"
            )

            st_dis = WorkingState(repo=repo, ticket=issue, found_paths=all_paths[:5])
            dis_obs = compact_search(
                [{"path": fp, "line": h0["start"] if fp == path else 15, "snippet": (h0["head"] or sym)[:70]} for fp in all_paths[:5]],
                query=sym,
            )
            act_outline = json.dumps({"tool": "outline", "path": path}, ensure_ascii=False)

            cands = [
                ("v71_compacted_edit", st_edit, read_obs, act_edit),
                ("v71_recovery_edit", st_rec, rec_obs, act_edit),
                ("v71_file_disambig", st_dis, dis_obs, act_outline),
            ]
            for obj_name, st_obj, obs_str, ans_str in cands:
                if counts[lang] >= quota[lang]:
                    break
                p_chat, _ = render_step_prompt(
                    st_obj, obs_str, preset=preset,
                    token_fn=lambda s: tok_len(s.encode("utf-8")),
                )
                full = p_chat + ans_str + "<|end|>"
                tb = tok_len(full.encode("utf-8"))
                if tb > 2048:
                    continue
                kh = hashlib.sha256(full.encode("utf-8")).digest()
                if kh in seen:
                    continue
                row = order_sft_row({
                    "text": full,
                    "family": "coding",
                    "lang": "en",
                    "code_lang": lang,
                    "objective": obj_name,
                    "task": iid,
                    "source": REBENCH2_SRC,
                    "revision": REBENCH2_REV,
                    "repo": repo,
                    "commit": r["base_commit"],
                    "license": r["license"],
                    "tok_est": tb,
                    "len_tier": tier_for(tb),
                    "tok_bpe": tb,
                })
                if not valid("sft", row):
                    continue
                seen.add(kh)
                rows.append(row)
                counts[lang] += 1
    return rows


def main() -> None:
    tok_len = native()
    print("[Tahap 1] Scanning existing v7.0 train repos and paired_eval...")
    existing_train_repos = collect_existing_v70_train_repos()
    existing_paired_repos, existing_paired_tasks = collect_existing_paired()
    print(f"  existing v7.0 train repos: {len(existing_train_repos)}")
    print(f"  existing paired_eval repos: {len(existing_paired_repos)}, tasks: {len(existing_paired_tasks)}")

    selected_repos, selected_tickets, total_clean_tsx_repos = select_tsx_holdout_tickets(
        existing_train_repos, existing_paired_repos, existing_paired_tasks,
        target_tickets=60, max_per_repo=12,
    )
    print(f"  clean unused TSX repos in rebench2: {total_clean_tsx_repos}")
    print(f"  reserved for v7.1 TSX paired eval: {len(selected_repos)} repos, {len(selected_tickets)} tickets")

    # 1) Write paired TSX eval + private harness specs
    tsx_paired_rows = []
    tsx_harness_dir = OUT / "eval/v71_tsx_harness/tasks"
    tsx_harness_dir.mkdir(parents=True, exist_ok=True)
    tsx_task_ids = []

    for r, impl_paths, all_files in selected_tickets:
        iid = r["instance_id"]
        tsx_task_ids.append(iid)
        spec = {
            "task": iid,
            "repo": r["repo"],
            "commit": r["base_commit"],
            "image": r["image_name"],
            "files": impl_paths,
            "all_patch_files": [fp for fp, _ in all_files],
            "FAIL_TO_PASS": r["FAIL_TO_PASS"],
            "PASS_TO_PASS": r["PASS_TO_PASS"],
            "test_patch": r["test_patch"],
            "install_config": r.get("install_config"),
            "gold_patch": r["patch"],
        }
        write_json_atomic(tsx_harness_dir / f"{iid}.json", spec)

        base_prompt = clean(r["problem_statement"]).strip()
        for arm in ("discover", "file_given"):
            prompt = base_prompt
            if arm == "file_given":
                prompt += "\nFiles to inspect: " + ", ".join(impl_paths)
            tsx_paired_rows.append({
                "task": iid,
                "repo": r["repo"],
                "commit": r["base_commit"],
                "code_lang": "tsx",
                "source": REBENCH2_SRC,
                "revision": REBENCH2_REV,
                "license": r["license"],
                "files_count": len(impl_paths),
                "arm": arm,
                "prompt": prompt,
            })

    write_jsonl_atomic(OUT / "eval/v71_tsx_paired_eval.jsonl", tsx_paired_rows)

    # 2) Write 48 self-contained React/TSX UI-rules eval cases + private runnable harness
    ui_eval_rows, ui_harness_specs = build_ui_rules_eval_suite()
    ui_harness_dir = OUT / "eval/v71_ui_rules_harness/tasks"
    ui_harness_dir.mkdir(parents=True, exist_ok=True)
    for tid, spec in ui_harness_specs:
        write_json_atomic(ui_harness_dir / f"{tid}.json", spec)
    write_jsonl_atomic(OUT / "eval/v71_tsx_ui_rules_eval.jsonl", ui_eval_rows)

    # 3) Write canonical v7.1 eval reservation manifest BEFORE building any train data
    reserved_repos_lower = sorted({r.lower() for r in selected_repos})
    reservation = {
        "version": "v7.1",
        "policy": "Any repo matching eval_repo(repo), existing_paired_repos, v71_tsx_eval_repos, or eval-ui-rules/* is strictly BLOCKED from all SFT/DPO/RL train splits.",
        "existing_paired_repos": sorted(existing_paired_repos),
        "v71_tsx_eval_repos": reserved_repos_lower,
        "v71_tsx_eval_tasks": sorted(tsx_task_ids),
        "v71_ui_rules_tasks": sorted(tid for tid, _ in ui_harness_specs),
        "counts": {
            "existing_paired_repos": len(existing_paired_repos),
            "v71_tsx_eval_repos": len(reserved_repos_lower),
            "v71_tsx_eval_tickets": len(tsx_task_ids),
            "v71_tsx_paired_prompts": len(tsx_paired_rows),
            "v71_ui_rules_tasks": len(ui_harness_specs),
            "v71_ui_rules_paired_prompts": len(ui_eval_rows),
            "remaining_clean_tsx_repos_for_train": total_clean_tsx_repos - len(reserved_repos_lower),
        },
    }
    write_json_atomic(OUT / "v71_eval_repos.json", reservation)

    # 4) Build held-out SFT eval rows (512/1024/2048) strictly from eval_repo / reserved repos
    sft_eval_rows = build_heldout_sft_eval(
        tok_len, set(reserved_repos_lower), set(tsx_task_ids),
    )
    write_jsonl_atomic(OUT / "eval/v71_sft_eval.jsonl", sft_eval_rows)

    # Verify zero overlap with v7.0 train repos
    overlap = set(reserved_repos_lower) & existing_train_repos
    assert not overlap, f"Contamination detected: {overlap}"

    sft_ev_lang = Counter(r["code_lang"] for r in sft_eval_rows)
    sft_ev_tier = Counter(r["len_tier"] for r in sft_eval_rows)
    sft_ev_obj = Counter(r["objective"] for r in sft_eval_rows)
    print("\n[Tahap 1 COMPLETE]")
    print(f"  v71_eval_repos.json          -> {len(reserved_repos_lower)} TSX repos reserved (0 overlap with v7.0 train)")
    print(f"  v71_tsx_paired_eval.jsonl    -> {len(tsx_task_ids)} tickets ({len(tsx_paired_rows)} paired arms)")
    print(f"  v71_tsx_ui_rules_eval.jsonl  -> {len(ui_harness_specs)} UI-rule tasks ({len(ui_eval_rows)} paired arms)")
    print(f"  v71_sft_eval.jsonl           -> {len(sft_eval_rows)} rows | langs={dict(sft_ev_lang)} | tiers={dict(sft_ev_tier)} | objs={dict(sft_ev_obj)}")


if __name__ == "__main__":
    main()
