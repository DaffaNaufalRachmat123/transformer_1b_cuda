#!/usr/bin/env python3
r"""
build_css_ts_ecosystem_v7.py — CSS3 & TypeScript/TSX Web Ecosystem Post-Training Builder (v7.0).

Implements the approved masterplan (`css_ts_ecosystem_plan.md`):
  - Pillar 1 (2,000 SFT): Modern CSS3 & Paired `.tsx` + `.module.css` (harvested from permissive OSS repos + responsive Grid/Flex/@container/dark-mode/:focus-visible blueprints, EN & JA standard + honorific).
  - Pillar 2 (1,400 SFT): Bidirectional Tailwind CSS <-> Raw CSS / CSS Modules + `clsx`/`cva` TSX.
  - Pillar 3 (  900 SFT): SCSS (`@mixin`/`@include`/nesting), CSS-in-JS (`styled-components` typed theme), & zero-runtime CSS Modules migration.
  - Pillar 4 (  900 SFT): Semantic HTML5, WCAG/ARIA (`a11y` dialog/tabs/combobox/live-region), & clean responsive `<svg>` TSX icons.
  - Pillar 5 (1,200 SFT): TypeScript Full-Stack Companions (`JS->Strict TS`, `tsconfig.json`/Vite, `Zod` `z.infer`, `GraphQL SDL` / `Prisma` / parameterized `SQL`).
  - Pillar 6 (1,100 SFT): Multi-File `unified diff` Repo Patching (`.tsx` + `.module.css` / `tsconfig.json`) & Bilingual Technical Consultation (EN & JA, standard + Business Keigo / Formal English).
  - DPO (+1,600 train / +80 eval, median length ratio ~1.00): Selector binding precision, responsive/a11y CSS vs `!important`/`outline:none`, multi-file unified diff hunk integrity, strict TS/Zod/parameterized SQL.
  - RL (+600 train / +60 eval + `eval_buckets/eval_web_ts_css.jsonl`): 100% verified by `web-ts-css-v1` (`tsx_css_pair`, `css_contract`, `multifile_diff`, `json_config`).
  - Strictly repository-disjoint between Eval (`adobe/react-spectrum` + eval-hash PRs) and Train (`mantinedev/mantine`, `Shopify/polaris`, `chakra-ui`, `ant-design`, `fluentui`, `mui`, `vite`, etc.).
  - Idempotently replaces any prior `v7_web_ts_css` rows if re-run, enforces C++ `bpe_v9.bin` bounds, updates Mode A, Mode B, manifests, and SHA256SUMS.
"""
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))

import verifier as V
from build_pretrain_css_web_shard import (
    LICENSE_OK,
    SKIP_PATH_RE,
    clean_code_doc,
    eval_repo,
    extract_git_repo_files,
    load_blocked_eval_repos,
)
from posttrain_v5_gold_sterilize import (
    DPO_DIR,
    LOCKFILE_RE,
    MODE_B_DIR,
    RL_DIR,
    SFT_DIR,
    build_and_load_cpp_bpe,
    norm_key,
    norm_sft_prompt,
    sanitize_scalar_str,
    sha256_file,
    write_jsonl_atomic,
)
from posttrain_v5_zero_defect_seal import AI_IDENTITY_LEAK_RE, PLACEHOLDER_LEAK_RE

V7_TAG = "v7_web_ts_css"

SYS_WEB_EN = "You are an expert software engineer specializing in TypeScript, TSX, modern CSS3, HTML5 accessibility, and full-stack web architecture."
SYS_WEB_JA = "あなたはTypeScript・TSX・モダンCSS3・HTML5アクセシビリティおよびWebアーキテクチャに精通したシニアソフトウェアエンジニアです。"
SYS_WEB_KEIGO = "あなたはTypeScript・TSX・モダンCSSに精通したシニアエンジニアです。丁寧かつ正確なビジネス敬語で解説とコードをご提示します。"
SYS_PATCH_EN = "You are an expert software engineer. Produce a minimal, accurate unified diff patch that resolves the issue cleanly across all affected files."


# ─────────────────────────────────────────────────────────────────────────────
# 1. Row Builders with Exact Native C++ BPE & Verifier Checks
# ─────────────────────────────────────────────────────────────────────────────
def make_sft_row(lib, sys_p: str, usr_p: str, ast_p: str, lang: str, code_lang: str, task: str):
    sys_s = sanitize_scalar_str(sys_p.strip())
    usr_s = sanitize_scalar_str(usr_p.strip())
    ast_s = sanitize_scalar_str(ast_p.strip())
    if not usr_s or not ast_s:
        return None
    for seg in (usr_s, ast_s):
        if any(t in seg for t in ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")):
            return None
    if ast_s.count("```") % 2 != 0:
        return None
    if AI_IDENTITY_LEAK_RE.search(ast_s) or PLACEHOLDER_LEAK_RE.search(ast_s):
        return None
    if LOCKFILE_RE.search(usr_s + "\n" + ast_s):
        return None
    if re.search(r"^diff --git a/\S+ b/\S+", ast_s, re.M) and "@@ " not in ast_s:
        return None
    txt = f"<|system|>{sys_s}<|user|>{usr_s}<|assistant|>{ast_s}<|end|>"
    tb = txt.encode("utf-8")
    L = lib.bpe_sft_check(tb, len(tb))
    if L <= 0 or L > 2048:
        return None
    tier = "512" if L <= 512 else ("1024" if L <= 1024 else "2048")
    return {
        "text": txt,
        "family": "coding",
        "lang": lang,
        "code_lang": code_lang,
        "task": f"{V7_TAG}_{task}",
        "source": f"{V7_TAG}_{task}",
        "tok_est": L,
        "len_tier": tier,
        "tok_bpe": L,
    }


def make_dpo_row(lib, sys_p: str, usr_p: str, ch_p: str, rj_p: str, lang: str, objective: str, task: str):
    sys_s = sanitize_scalar_str(sys_p.strip())
    usr_s = sanitize_scalar_str(usr_p.strip())
    ch_s = sanitize_scalar_str(ch_p.strip())
    rj_s = sanitize_scalar_str(rj_p.strip())
    if not usr_s or not ch_s or not rj_s or norm_key(ch_s) == norm_key(rj_s):
        return None
    for seg in (usr_s, ch_s, rj_s):
        if any(t in seg for t in ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")):
            return None
    if ch_s.count("```") % 2 != 0 or rj_s.count("```") % 2 != 0:
        return None
    if LOCKFILE_RE.search(usr_s + "\n" + ch_s):
        return None
    if re.search(r"^diff --git a/\S+ b/\S+", ch_s, re.M) and "@@ " not in ch_s:
        return None
    lratio = len(ch_s) / max(1, len(rj_s))
    if lratio < 0.70 or lratio > 1.40:
        return None
    sb, pb, cb, rb = sys_s.encode("utf-8"), usr_s.encode("utf-8"), ch_s.encode("utf-8"), rj_s.encode("utf-8")
    L = lib.bpe_dpo_check(sb, len(sb), pb, len(pb), cb, len(cb), rb, len(rb))
    if L <= 0 or L > 2048:
        return None
    tier = "512" if L <= 512 else ("1024" if L <= 1024 else "2048")
    return {
        "system": sys_s,
        "prompt": usr_s,
        "chosen": ch_s,
        "rejected": rj_s,
        "lang": lang,
        "objective": objective,
        "task": f"{V7_TAG}_{task}",
        "source": f"{V7_TAG}_{task}",
        "tok_est": L,
        "len_tier": tier,
        "tok_bpe": L,
    }


def make_rl_row(lib, sys_p: str, usr_p: str, spec_dict: dict, exp_out: str, lang: str, task: str):
    sys_s = sanitize_scalar_str(sys_p.strip())
    usr_s = sanitize_scalar_str(usr_p.strip())
    exp_s = sanitize_scalar_str(exp_out.strip())
    if not usr_s or not exp_s:
        return None
    if any(t in usr_s for t in ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")):
        return None
    sb, pb = sys_s.encode("utf-8"), usr_s.encode("utf-8")
    Lp = lib.bpe_rl_prompt_len(sb, len(sb), pb, len(pb))
    if Lp <= 0 or Lp > 1500:
        return None
    tests_str = json.dumps(spec_dict, ensure_ascii=False)
    if V.verify_web_ts_css(exp_s, exp_s, tests_str) < 0.99:
        return None
    tier = "512" if Lp <= 352 else ("1024" if Lp <= 896 else "2048")
    return {
        "system": sys_s,
        "prompt": usr_s,
        "setup": "web-ts-css-v1",
        "tests": tests_str,
        "expected_output": exp_s,
        "mock_input": "",
        "kind": f"{V7_TAG}_{spec_dict.get('submode','css')}",
        "lang": lang,
        "task": f"{V7_TAG}_{task}",
        "tok_est": Lp,
        "len_tier": tier,
        "tok_bpe": Lp,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. Harvest Authentic OSS CSS/TSX/SCSS/HTML/SVG/Config/PR Assets (Train vs Eval Disjoint)
# ─────────────────────────────────────────────────────────────────────────────
def harvest_oss_web_assets(blocked_repos: set[str], rng: random.Random):
    train_assets = defaultdict(list)
    eval_assets = defaultdict(list)

    for g in sorted(glob.glob(str(ROOT / "data/ts_v3_cache/*.git"))):
        gp = Path(g)
        slug = gp.stem.replace("_", "/", 1)
        if slug.lower() in blocked_repos:
            continue
        is_eval_repo = eval_repo(slug)
        target = eval_assets if is_eval_repo else train_assets
        files = extract_git_repo_files(gp)

        by_dir = {}
        for p, c in files.items():
            by_dir.setdefault(os.path.dirname(p), {})[os.path.basename(p)] = (p, c)

        for d, entries in by_dir.items():
            css_list = [(b, p, c) for b, (p, c) in entries.items() if b.lower().endswith((".css", ".scss"))]
            tsx_list = [
                (b, p, c)
                for b, (p, c) in entries.items()
                if b.lower().endswith(".tsx") and not b.lower().endswith((".test.tsx", ".spec.tsx", ".stories.tsx"))
            ]
            for cb, cp, cc in css_list:
                if len(cc) <= 3600 and V._check_css_syntax(cc, min_decls=2) and "lorem ipsum" not in cc.lower():
                    ext_kind = "scss" if cb.lower().endswith(".scss") else "css"
                    target[ext_kind].append((slug, cp, cc))
                    stem = cb.split(".")[0].lower()
                    for tb, tp, tc in tsx_list:
                        if (cb in tc or tb.split(".")[0].lower() == stem) and len(tc) <= 3800 and "lorem ipsum" not in tc.lower():
                            target["paired_css_tsx"].append((slug, cp, cc, tp, tc))
                            break
            for tb, tp, tc in tsx_list:
                if len(tc) <= 3600 and "lorem ipsum" not in tc.lower():
                    if "className=" in tc and any(u in tc for u in ("flex ", "grid ", "items-center", "justify-between", "px-", "py-", "rounded-")):
                        target["tailwind_tsx"].append((slug, tp, tc))
                    if "styled." in tc or "@emotion" in tc or "createStyles" in tc:
                        target["css_in_js"].append((slug, tp, tc))
                    if any(a in tc for a in ("aria-label", "aria-expanded", "aria-controls", "role=\"dialog\"", "role=\"tablist\"", "aria-live")):
                        target["a11y_tsx"].append((slug, tp, tc))
            for b, (p, c) in entries.items():
                bl = b.lower()
                if bl.endswith(".html") and 80 <= len(c) <= 3200 and "lorem ipsum" not in c.lower():
                    target["html"].append((slug, p, c))
                elif bl.endswith(".svg") and 80 <= len(c) <= 2200 and "viewBox" in c:
                    target["svg"].append((slug, p, c))
                elif bl == "tsconfig.json" and 60 <= len(c) <= 2600:
                    try:
                        parsed = json.loads(c)
                        if isinstance(parsed, dict) and "compilerOptions" in parsed:
                            target["tsconfig"].append((slug, p, json.dumps(parsed, indent=2)))
                    except Exception:
                        pass

    # Harvest real permissive PR unified diffs touching CSS/SCSS/HTML/SVG/Config/Schema
    for p in sorted(glob.glob(str(ROOT / "data/code11_download/prs-train-*.parquet"))):
        tbl = pq.read_table(p, columns=["repo", "license", "problem_statement", "patch"])
        for repo, lic, prob, patch in zip(
            tbl["repo"].to_pylist(),
            tbl["license"].to_pylist(),
            tbl["problem_statement"].to_pylist(),
            tbl["patch"].to_pylist(),
        ):
            if not repo or not patch or not prob or lic not in LICENSE_OK:
                continue
            if repo.lower() in blocked_repos or SKIP_PATH_RE.search(patch) or LOCKFILE_RE.search(patch):
                continue
            if len(patch) > 4800 or len(prob) < 40 or "lorem ipsum" in (prob + patch).lower():
                continue
            if not re.search(r"diff --git a/\S+\.(?:css|scss|html|svg|graphql|gql|prisma|sql)\b|tsconfig\.json|vite\.config|tailwind\.config", patch):
                continue
            ok_h, paths = V._check_unified_diff_hunks(patch.strip())
            if not ok_h:
                continue
            dest = eval_assets if eval_repo(repo) else train_assets
            dest["real_prs"].append((repo, prob.strip()[:1400], patch.strip(), paths))

    for d in (train_assets, eval_assets):
        for k in d:
            rng.shuffle(d[k])
    print("[OSS-TRAIN-ASSETS]", {k: len(v) for k, v in train_assets.items()})
    print("[OSS-EVAL-ASSETS] ", {k: len(v) for k, v in eval_assets.items()})
    return train_assets, eval_assets


# ─────────────────────────────────────────────────────────────────────────────
# 3. High-Precision Parametric Engineering Generators (Verifiable Contracts!)
# ─────────────────────────────────────────────────────────────────────────────
UI_COMPONENTS = [
    ("PricingCard", "pricingTierCard", "pricing tier card", "料金プランカード", "--card-bg", "--card-border", "768px"),
    ("NotificationBanner", "alertBanner", "dismissible notification banner", "通知バナー", "--banner-surface", "--banner-accent", "640px"),
    ("DataMetricTile", "metricTile", "KPI analytics metric tile", "KPI指標タイル", "--tile-bg", "--tile-ring", "720px"),
    ("SidebarNavItem", "navEntry", "collapsible sidebar navigation item", "サイドバーナビ項目", "--nav-hover", "--nav-active", "960px"),
    ("UserAvatarMenu", "profileTrigger", "user profile dropdown trigger", "プロフィールメニューボタン", "--menu-bg", "--menu-focus", "600px"),
    ("SearchFilterBar", "filterToolbar", "responsive search and filter toolbar", "検索フィルターバー", "--toolbar-bg", "--toolbar-border", "840px"),
    ("ModalDialogShell", "dialogOverlay", "accessible modal dialog container", "モーダルダイアログ枠", "--modal-surface", "--modal-backdrop", "680px"),
    ("KanbanTaskCard", "taskCard", "draggable kanban board card", "カンバンタスクカード", "--task-surface", "--task-shadow", "700px"),
    ("AccordionSection", "accordionPanel", "accessible disclosure accordion panel", "アコーディオンパネル", "--panel-bg", "--panel-divider", "640px"),
    ("ToastStatusItem", "toastItem", "live status toast notification", "トースト通知コンポーネント", "--toast-bg", "--toast-border", "560px"),
    ("FileUploadDropzone", "dropzoneBox", "keyboard-accessible file upload dropzone", "ファイルアップロード領域", "--drop-bg", "--drop-active", "768px"),
    ("PaginationControls", "pagerBar", "accessible table pagination bar", "ページネーションバー", "--pager-bg", "--pager-focus", "620px"),
    ("StepperProgress", "stepperTrack", "multi-step checkout progress indicator", "ステップ進捗バー", "--step-active", "--step-muted", "800px"),
    ("CodeSnippetBox", "snippetFrame", "copyable code snippet container", "コードスニペット枠", "--code-bg", "--code-border", "740px"),
    ("EmptyStatePanel", "emptyContainer", "centered empty-state callout panel", "空状態プレースホルダー", "--empty-bg", "--empty-accent", "640px"),
    ("BreadcrumbTrail", "crumbList", "semantic breadcrumb navigation trail", "パンくずリスト", "--crumb-text", "--crumb-sep", "580px"),
]

LAYOUT_MODES = [
    ("grid_2col", "display: grid;\n  grid-template-columns: minmax(0, 1fr) auto;", "grid-template-columns: 1fr;", "grid grid-cols-[minmax(0,1fr)_auto] max-md:grid-cols-1"),
    ("flex_between", "display: flex;\n  align-items: center;\n  justify-content: space-between;", "flex-direction: column;\n    align-items: stretch;", "flex items-center justify-between max-md:flex-col max-md:items-stretch"),
    ("grid_autofit", "display: grid;\n  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));", "grid-template-columns: 1fr;", "grid grid-cols-[repeat(auto-fit,minmax(220px,1fr))] max-sm:grid-cols-1"),
    ("flex_start_wrap", "display: flex;\n  flex-wrap: wrap;\n  align-items: flex-start;", "flex-direction: column;", "flex flex-wrap items-start max-sm:flex-col"),
]

SPACING_TOKENS = [
    ("12px", "16px", "8px", "gap-3 p-4 rounded-lg"),
    ("16px", "20px", "12px", "gap-4 p-5 rounded-xl"),
    ("10px", "14px", "6px", "gap-2.5 p-3.5 rounded-md"),
    ("20px", "24px", "16px", "gap-5 p-6 rounded-2xl"),
]


def build_paired_tsx_css_case(idx: int):
    comp, cls_root, desc_en, desc_ja, v_bg, v_bdr, bp = UI_COMPONENTS[idx % len(UI_COMPONENTS)]
    _, lay_main, lay_mob, tw_lay = LAYOUT_MODES[(idx // len(UI_COMPONENTS)) % len(LAYOUT_MODES)]
    gap_px, pad_px, rad_px, tw_sp = SPACING_TOKENS[(idx // (len(UI_COMPONENTS) * len(LAYOUT_MODES))) % len(SPACING_TOKENS)]
    cls_title = f"{cls_root}Title"
    cls_meta = f"{cls_root}Meta"

    css_code = (
        f".{cls_root} {{\n"
        f"  box-sizing: border-box;\n"
        f"  {lay_main}\n"
        f"  gap: var(--space-gap, {gap_px});\n"
        f"  padding: clamp(10px, 2vw, {pad_px});\n"
        f"  border-radius: {rad_px};\n"
        f"  background-color: var({v_bg}, #ffffff);\n"
        f"  border: 1px solid var({v_bdr}, #e2e8f0);\n"
        f"}}\n\n"
        f".{cls_title} {{\n"
        f"  margin: 0;\n"
        f"  min-width: 0;\n"
        f"  font-size: clamp(0.95rem, 1.4vw, 1.125rem);\n"
        f"  font-weight: 600;\n"
        f"  overflow-wrap: anywhere;\n"
        f"}}\n\n"
        f".{cls_meta} {{\n"
        f"  font-size: 0.875rem;\n"
        f"  color: var(--text-muted, #475569);\n"
        f"}}\n\n"
        f".{cls_root}:focus-visible {{\n"
        f"  outline: 2px solid var(--focus-ring, #2563eb);\n"
        f"  outline-offset: 2px;\n"
        f"}}\n\n"
        f"@media (prefers-color-scheme: dark) {{\n"
        f"  .{cls_root} {{\n"
        f"    background-color: var({v_bg}-dark, #0f172a);\n"
        f"    border-color: var({v_bdr}-dark, #334155);\n"
        f"  }}\n"
        f"}}\n\n"
        f"@media (max-width: {bp}) {{\n"
        f"  .{cls_root} {{\n"
        f"    {lay_mob}\n"
        f"  }}\n"
        f"}}"
    )

    tsx_code = (
        f"import React from 'react';\n"
        f"import styles from './{comp}.module.css';\n\n"
        f"export interface {comp}Props {{\n"
        f"  title: string;\n"
        f"  subtitle?: string;\n"
        f"  ariaLabel?: string;\n"
        f"}}\n\n"
        f"export function {comp}({{ title, subtitle, ariaLabel }}: {comp}Props): JSX.Element {{\n"
        f"  return (\n"
        f"    <section\n"
        f"      className={{styles.{cls_root}}}\n"
        f"      aria-label={{ariaLabel ?? title}}\n"
        f"      tabIndex={{0}}\n"
        f"    >\n"
        f"      <h3 className={{styles.{cls_title}}}>{{title}}</h3>\n"
        f"      {{subtitle ? <span className={{styles.{cls_meta}}}>{{subtitle}}</span> : null}}\n"
        f"    </section>\n"
        f"  );\n"
        f"}}"
    )

    tw_tsx_code = (
        f"import React from 'react';\n\n"
        f"export interface {comp}Props {{\n"
        f"  title: string;\n"
        f"  subtitle?: string;\n"
        f"  ariaLabel?: string;\n"
        f"}}\n\n"
        f"export function {comp}({{ title, subtitle, ariaLabel }}: {comp}Props): JSX.Element {{\n"
        f"  return (\n"
        f"    <section\n"
        f"      className=\"box-border {tw_lay} {tw_sp} border border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-900 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600\"\n"
        f"      aria-label={{ariaLabel ?? title}}\n"
        f"      tabIndex={{0}}\n"
        f"    >\n"
        f"      <h3 className=\"m-0 min-w-0 text-base font-semibold break-words\">{{title}}</h3>\n"
        f"      {{subtitle ? <span className=\"text-sm text-slate-600 dark:text-slate-400\">{{subtitle}}</span> : null}}\n"
        f"    </section>\n"
        f"  );\n"
        f"}}"
    )

    # Multi-file unified diff patch fixing overflow/z-index/focus-visible + missing ARIA on this exact component!
    multifile_diff = (
        f"diff --git a/src/components/{comp}.module.css b/src/components/{comp}.module.css\n"
        f"--- a/src/components/{comp}.module.css\n"
        f"+++ b/src/components/{comp}.module.css\n"
        f"@@ -1,4 +1,9 @@\n"
        f" .{cls_root} {{\n"
        f"+  box-sizing: border-box;\n"
        f"   gap: {gap_px};\n"
        f"-  outline: none;\n"
        f"+  border-radius: {rad_px};\n"
        f"+}}\n"
        f"+.{cls_root}:focus-visible {{\n"
        f"+  outline: 2px solid var(--focus-ring, #2563eb);\n"
        f"+  outline-offset: 2px;\n"
        f" }}\n"
        f"diff --git a/src/components/{comp}.tsx b/src/components/{comp}.tsx\n"
        f"--- a/src/components/{comp}.tsx\n"
        f"+++ b/src/components/{comp}.tsx\n"
        f"@@ -4,3 +4,3 @@\n"
        f" export function {comp}({{ title }}: {{ title: string }}): JSX.Element {{\n"
        f"-  return <div className={{styles.{cls_root}}}>{{title}}</div>;\n"
        f"+  return <section className={{styles.{cls_root}}} aria-label={{title}} tabIndex={{0}}>{{title}}</section>;\n"
        f" }}"
    )

    return {
        "comp": comp,
        "cls_root": cls_root,
        "cls_title": cls_title,
        "cls_meta": cls_meta,
        "desc_en": desc_en,
        "desc_ja": desc_ja,
        "bp": bp,
        "v_bg": v_bg,
        "css": css_code,
        "tsx": tsx_code,
        "tw_tsx": tw_tsx_code,
        "diff": multifile_diff,
    }


# Full-Stack Companion Generators (JS->Strict TS, Zod, GraphQL/Prisma/Parameterized SQL, tsconfig.json)
DOMAIN_ENTITIES = [
    ("InvoiceRecord", "invoices", "invoiceId", "amountCents", "currencyCode", "paidAt"),
    ("CustomerSubscription", "subscriptions", "subscriptionId", "planSeatCount", "billingCycle", "renewsAt"),
    ("InventorySku", "inventory_skus", "skuCode", "onHandQty", "warehouseZone", "updatedAt"),
    ("WebhookDelivery", "webhook_deliveries", "deliveryId", "statusCode", "targetEndpoint", "deliveredAt"),
    ("AuditLogEntry", "audit_logs", "entryId", "latencyMs", "actorEmail", "recordedAt"),
    ("ShipmentManifest", "shipments", "shipmentId", "weightGrams", "carrierCode", "dispatchedAt"),
    ("SupportTicket", "support_tickets", "ticketId", "priorityScore", "assignedQueue", "resolvedAt"),
    ("FeatureFlagRule", "feature_flags", "flagKey", "rolloutPercent", "environmentTag", "modifiedAt"),
    ("CourseEnrollment", "enrollments", "enrollmentId", "completedUnits", "cohortCode", "enrolledAt"),
    ("SensorTelemetry", "sensor_readings", "readingId", "temperatureMilliC", "deviceSerial", "capturedAt"),
    ("PaymentSettlement", "settlements", "settlementId", "netAmountCents", "merchantAccount", "settledAt"),
    ("DocumentRevision", "doc_revisions", "revisionId", "byteLength", "authorHandle", "publishedAt"),
]


def build_companion_ts_case(idx: int):
    ent, tbl, id_f, num_f, str_f, ts_f = DOMAIN_ENTITIES[idx % len(DOMAIN_ENTITIES)]
    limit_val = 10 + (idx % 40) * 5

    js_legacy = (
        f"export async function fetchActive{ent}s(db, filter) {{\n"
        f"  const minVal = filter && filter.min != null ? filter.min : 0;\n"
        f"  const rows = await db.query(\n"
        f"    'SELECT {id_f}, {num_f}, {str_f}, {ts_f} FROM {tbl} WHERE {num_f} >= $1 ORDER BY {ts_f} DESC LIMIT {limit_val}',\n"
        f"    [minVal]\n"
        f"  );\n"
        f"  return rows.map((r) => ({{ id: String(r.{id_f}), metric: Number(r.{num_f}), tag: r.{str_f} }}));\n"
        f"}}"
    )

    ts_strict = (
        f"import {{ z }} from 'zod';\n\n"
        f"export const {ent}RowSchema = z.object({{\n"
        f"  {id_f}: z.string().min(1),\n"
        f"  {num_f}: z.number().int().nonnegative(),\n"
        f"  {str_f}: z.string().min(1),\n"
        f"  {ts_f}: z.string().datetime(),\n"
        f"}});\n\n"
        f"export type {ent}Row = z.infer<typeof {ent}RowSchema>;\n\n"
        f"export interface QueryExecutor {{\n"
        f"  query<T = unknown>(sql: string, params: readonly unknown[]): Promise<readonly T[]>;\n"
        f"}}\n\n"
        f"export interface {ent}Summary {{\n"
        f"  readonly id: string;\n"
        f"  readonly metric: number;\n"
        f"  readonly tag: string;\n"
        f"}}\n\n"
        f"export async function fetchActive{ent}s(\n"
        f"  db: QueryExecutor,\n"
        f"  filter?: {{ readonly min?: number }},\n"
        f"): Promise<{ent}Summary[]> {{\n"
        f"  const minVal = filter?.min ?? 0;\n"
        f"  const rawRows = await db.query(\n"
        f"    'SELECT {id_f}, {num_f}, {str_f}, {ts_f} FROM {tbl} WHERE {num_f} >= $1 ORDER BY {ts_f} DESC LIMIT {limit_val}',\n"
        f"    [minVal],\n"
        f"  );\n"
        f"  return rawRows.map((row) => {{\n"
        f"    const parsed = {ent}RowSchema.parse(row);\n"
        f"    return {{ id: parsed.{id_f}, metric: parsed.{num_f}, tag: parsed.{str_f} }};\n"
        f"  }});\n"
        f"}}"
    )

    ts_bad_unsafe = (
        f"export async function fetchActive{ent}s(db: any, filter: any): Promise<any> {{\n"
        f"  // @ts-ignore\n"
        f"  const rows = await db.query(`SELECT * FROM {tbl} WHERE {num_f} >= ${{filter.min}}`);\n"
        f"  return rows;\n"
        f"}}"
    )

    graphql_prisma = (
        f"```graphql\n"
        f"type {ent} {{\n"
        f"  {id_f}: ID!\n"
        f"  {num_f}: Int!\n"
        f"  {str_f}: String!\n"
        f"  {ts_f}: String!\n"
        f"}}\n\n"
        f"type Query {{\n"
        f"  list{ent}s(minMetric: Int = 0, limit: Int = {limit_val}): [{ent}!]!\n"
        f"}}\n"
        f"```\n\n"
        f"```typescript\n"
        f"export interface List{ent}sArgs {{\n"
        f"  readonly minMetric?: number;\n"
        f"  readonly limit?: number;\n"
        f"}}\n\n"
        f"export interface {ent}Repository {{\n"
        f"  findMany(args: {{ where: {{ {num_f}: {{ gte: number }} }}; take: number }}): Promise<Array<{{\n"
        f"    {id_f}: string;\n"
        f"    {num_f}: number;\n"
        f"    {str_f}: string;\n"
        f"    {ts_f}: Date;\n"
        f"  }}>>;\n"
        f"}}\n\n"
        f"export async function resolveList{ent}s(\n"
        f"  repo: {ent}Repository,\n"
        f"  args: List{ent}sArgs,\n"
        f") {{\n"
        f"  const take = Math.min(100, Math.max(1, args.limit ?? {limit_val}));\n"
        f"  const rows = await repo.findMany({{\n"
        f"    where: {{ {num_f}: {{ gte: args.minMetric ?? 0 }} }},\n"
        f"    take,\n"
        f"  }});\n"
        f"  return rows.map((r) => ({{ ...r, {ts_f}: r.{ts_f}.toISOString() }}));\n"
        f"}}\n"
        f"```"
    )

    return {
        "ent": ent,
        "tbl": tbl,
        "limit_val": limit_val,
        "js_legacy": js_legacy,
        "ts_strict": ts_strict,
        "ts_bad_unsafe": ts_bad_unsafe,
        "graphql_prisma": graphql_prisma,
    }


def main():
    t0 = time.time()
    rng = random.Random(20261222)
    lib = build_and_load_cpp_bpe()
    blocked_repos = load_blocked_eval_repos()

    # Load existing non-v7 datasets & global protected eval keys
    global_eval_keys = set()

    def _read_non_v7(path: Path, is_sft: bool, add_to_eval: bool):
        rows = []
        if not path.is_file():
            return rows
        for ln in open(path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            tag = str(r.get("source") or r.get("task") or r.get("kind") or "")
            if V7_TAG in tag:
                continue
            rows.append(r)
            if add_to_eval:
                pk = norm_sft_prompt(r["text"]) if is_sft else norm_key(r.get("prompt", ""))
                if pk:
                    global_eval_keys.add(pk)
        return rows

    base_sft_eval = _read_non_v7(SFT_DIR / "eval.jsonl", is_sft=True, add_to_eval=True)
    base_dpo_eval = _read_non_v7(DPO_DIR / "eval.jsonl", is_sft=False, add_to_eval=True)
    base_rl_eval = _read_non_v7(RL_DIR / "eval.jsonl", is_sft=False, add_to_eval=True)

    for bp in sorted((RL_DIR / "eval_buckets").glob("*.jsonl")):
        if bp.name == "eval_web_ts_css.jsonl":
            continue
        _read_non_v7(bp, is_sft=False, add_to_eval=True)
    for bp in sorted((RL_DIR / "benchmark").glob("*.jsonl")):
        for ln in open(bp, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                global_eval_keys.add(norm_key(r.get("prompt", "") or r.get("problem_statement", "")))
    off_ev = ROOT / "data/code11_post/offline_eval.jsonl"
    if off_ev.is_file():
        for ln in open(off_ev, encoding="utf-8"):
            if ln.strip():
                global_eval_keys.add(norm_key(json.loads(ln).get("prompt", "")))
    global_eval_keys.discard("")

    base_sft_train = _read_non_v7(SFT_DIR / "train.jsonl", is_sft=True, add_to_eval=False)
    base_dpo_train = _read_non_v7(DPO_DIR / "train.jsonl", is_sft=False, add_to_eval=False)
    base_rl_train = _read_non_v7(RL_DIR / "train.jsonl", is_sft=False, add_to_eval=False)

    sft_seen = set(global_eval_keys) | {norm_sft_prompt(r["text"]) for r in base_sft_train}
    rl_seen = set(global_eval_keys) | {norm_key(r.get("prompt", "")) for r in base_rl_train}
    dpo_pair_seen = {(norm_key(r["prompt"]), norm_key(r["chosen"]), norm_key(r["rejected"])) for r in base_dpo_train}

    print(
        f"[V7-BASE] SFT={len(base_sft_train):,} (eval={len(base_sft_eval):,}) | "
        f"DPO={len(base_dpo_train):,} (eval={len(base_dpo_eval):,}) | "
        f"RL={len(base_rl_train):,} (eval={len(base_rl_eval):,}) | protected_eval={len(global_eval_keys):,}"
    )

    train_oss, eval_oss = harvest_oss_web_assets(blocked_repos, rng)

    # ── STEP A: Build NEW EVAL rows FIRST (+250 SFT eval, +80 DPO eval, +60 RL eval) ──
    new_sft_eval, new_dpo_eval, new_rl_eval = [], [], []
    eval_seen = set(global_eval_keys)

    def _add_ev_sft(row):
        if not row:
            return False
        pk = norm_sft_prompt(row["text"])
        if not pk or pk in eval_seen:
            return False
        eval_seen.add(pk)
        global_eval_keys.add(pk)
        sft_seen.add(pk)
        rl_seen.add(pk)
        new_sft_eval.append(row)
        return True

    def _add_ev_dpo(row):
        if not row:
            return False
        pk = norm_key(row["prompt"])
        if not pk or pk in eval_seen:
            return False
        eval_seen.add(pk)
        global_eval_keys.add(pk)
        sft_seen.add(pk)
        rl_seen.add(pk)
        new_dpo_eval.append(row)
        return True

    def _add_ev_rl(row):
        if not row:
            return False
        pk = norm_key(row["prompt"])
        if not pk or pk in eval_seen:
            return False
        eval_seen.add(pk)
        global_eval_keys.add(pk)
        sft_seen.add(pk)
        rl_seen.add(pk)
        new_rl_eval.append(row)
        return True

    # Populate Eval from eval-disjoint `adobe/react-spectrum` + eval-hash PRs + reserved indices [9000..9400]
    for slug, cp, cc, tp, tc in eval_oss.get("paired_css_tsx", [])[:90]:
        if len(new_sft_eval) >= 85:
            break
        pr = f"Implement the companion TypeScript/TSX component (`{os.path.basename(tp)}`) that binds cleanly to the following CSS stylesheet (`{os.path.basename(cp)}`) from `{slug}`:\n\n```css\n{cc}\n```"
        ans = f"```tsx\n{tc}\n```"
        _add_ev_sft(make_sft_row(lib, SYS_WEB_EN, pr, ans, "en", "tsx", "eval_oss_paired_tsx_css"))

    for repo, prob, patch, _ in eval_oss.get("real_prs", [])[:50]:
        if len(new_sft_eval) >= 125:
            break
        pr = f"Repository: `{repo}`\n\nResolve the following web/CSS/TypeScript issue by producing a minimal `unified diff` patch:\n\n{prob}"
        ans = f"```diff\n{patch}\n```"
        _add_ev_sft(make_sft_row(lib, SYS_PATCH_EN, pr, ans, "en", "tsx", "eval_real_pr_diff"))

    for ev_i in range(9000, 9450):
        c = build_paired_tsx_css_case(ev_i)
        comp_c = build_companion_ts_case(ev_i)
        tag_id = f"evalspec-{ev_i}"
        if len(new_rl_eval) < 25:
            pr = (
                f"[{tag_id}] Build a responsive, keyboard-accessible `{c['comp']}` React TSX component and its `{c['comp']}.module.css` stylesheet "
                f"for a {c['desc_en']}. Requirements:\n"
                f"1. In CSS (` ```css `), define `.{c['cls_root']}`, `.{c['cls_title']}`, `:focus-visible`, `@media (prefers-color-scheme: dark)`, and `@media (max-width: {c['bp']})` without `!important` or `outline: none`.\n"
                f"2. In TSX (` ```tsx `), export `{c['comp']}` binding `styles.{c['cls_root']}` and `styles.{c['cls_title']}` with `aria-label`."
            )
            exp = f"```css\n{c['css']}\n```\n\n```tsx\n{c['tsx']}\n```"
            spec = {
                "submode": "tsx_css_pair",
                "require_css_tokens": [f".{c['cls_root']}", ":focus-visible", "@media (prefers-color-scheme: dark)", f"@media (max-width: {c['bp']})"],
                "require_tsx_tokens": [f"export function {c['comp']}", "aria-label"],
                "forbid_patterns": ["outline: none"],
            }
            _add_ev_rl(make_rl_row(lib, SYS_WEB_EN, pr, spec, exp, "en", "rl_eval_tsx_css_pair"))
        elif len(new_rl_eval) < 45:
            pr = (
                f"[{tag_id}] Produce a valid two-file `unified diff` patch (`src/components/{c['comp']}.module.css` and `src/components/{c['comp']}.tsx`) "
                f"that removes `outline: none;`, adds `box-sizing: border-box;` and `:focus-visible` focus ring styling, and upgrades the `<div>` to an accessible `<section>` with `aria-label` and `tabIndex={{0}}`."
            )
            exp = f"```diff\n{c['diff']}\n```"
            spec = {
                "submode": "multifile_diff",
                "min_files": 2,
                "require_exts": [".css", ".tsx"],
                "require_added": ["box-sizing: border-box;", ":focus-visible", "aria-label={title}"],
                "require_removed": ["outline: none;"],
            }
            _add_ev_rl(make_rl_row(lib, SYS_PATCH_EN, pr, spec, exp, "en", "rl_eval_multifile_diff"))
        elif len(new_rl_eval) < 60:
            strict_cfg = {
                "compilerOptions": {
                    "target": "ES2022",
                    "module": "ESNext",
                    "moduleResolution": "bundler",
                    "jsx": "react-jsx",
                    "strict": True,
                    "noUncheckedIndexedAccess": True,
                    "baseUrl": ".",
                    "paths": {f"@{c['comp'].lower()}/*": [f"src/{c['comp'].lower()}/*"]},
                },
                "include": ["src"],
            }
            pr = (
                f"[{tag_id}] Output a strict `tsconfig.json` (` ```json `) for a React TSX bundler workspace setting `target` to `\"ES2022\"`, "
                f"`moduleResolution` to `\"bundler\"`, `jsx` to `\"react-jsx\"`, `strict` to `true`, `noUncheckedIndexedAccess` to `true`, "
                f"and mapping path alias `\"@{c['comp'].lower()}/*\"` to `[\"src/{c['comp'].lower()}/*\"]`."
            )
            exp = f"```json\n{json.dumps(strict_cfg, indent=2)}\n```"
            spec = {
                "submode": "json_config",
                "require_kv": {
                    "compilerOptions.strict": True,
                    "compilerOptions.moduleResolution": "bundler",
                    "compilerOptions.jsx": "react-jsx",
                    "compilerOptions.noUncheckedIndexedAccess": True,
                },
            }
            _add_ev_rl(make_rl_row(lib, SYS_WEB_EN, pr, spec, exp, "en", "rl_eval_tsconfig"))
        elif len(new_dpo_eval) < 40:
            pr = f"[{tag_id}] Create `{c['comp']}.module.css` and `{c['comp']}.tsx` for an accessible, responsive {c['desc_en']}."
            good = f"```css\n{c['css']}\n```\n\n```tsx\n{c['tsx']}\n```"
            bad_css = c["css"].replace(f".{c['cls_title']}", ".wrongOrphanHeader").replace(":focus-visible", ":focus").replace("2px solid var(--focus-ring, #2563eb)", "none !important")
            bad = f"```css\n{bad_css}\n```\n\n```tsx\n{c['tsx']}\n```"
            _add_ev_dpo(make_dpo_row(lib, SYS_WEB_EN, pr, good, bad, "en", "tsx_css_selector_and_a11y", "dpo_eval_pair"))
        elif len(new_dpo_eval) < 80:
            pr = f"[{tag_id}] Migrate the following JavaScript database query helper for `{comp_c['ent']}` to strict TypeScript with Zod validation:\n\n```javascript\n{comp_c['js_legacy']}\n```"
            good = f"```typescript\n{comp_c['ts_strict']}\n```"
            pad_bad = (
                f"```typescript\n// Migrated TypeScript implementation for {comp_c['ent']} records table ({comp_c['tbl']})\n"
                f"// Uses flexible dynamic types to avoid strict compiler errors during query execution\n"
                f"{comp_c['ts_bad_unsafe']}\n"
                f"// Export default alias for backward compatibility with legacy callers\n"
                f"export default fetchActive{comp_c['ent']}s;\n```"
            )
            # Match length closely if needed
            if not (0.70 <= len(good) / max(1, len(pad_bad)) <= 1.40):
                pad_bad = f"```typescript\n{comp_c['ts_strict'].replace(': QueryExecutor', ': any').replace('z.infer<typeof ' + comp_c['ent'] + 'RowSchema>', 'any')}\n```"
            _add_ev_dpo(make_dpo_row(lib, SYS_WEB_EN, pr, good, pad_bad, "en", "strict_ts_zod_sql", "dpo_eval_strict_ts"))
        elif len(new_sft_eval) < 250:
            if ev_i % 2 == 0:
                pr = f"[{tag_id}] Convert the following CSS Module + TSX component (`{c['comp']}`) into an equivalent Tailwind CSS React TSX component:\n\n```css\n{c['css']}\n```\n\n```tsx\n{c['tsx']}\n```"
                _add_ev_sft(make_sft_row(lib, SYS_WEB_EN, pr, f"```tsx\n{c['tw_tsx']}\n```", "en", "tsx", "eval_css_to_tailwind"))
            else:
                pr = f"[{tag_id}] 恐れ入りますが、`{comp_c['ent']}` 用の GraphQL スキーマ定義と型安全な TypeScript リゾルバ実装をビジネス敬語でご提示いただけますでしょうか。"
                ans = f"かしこまりました。`{comp_c['ent']}` の GraphQL スキーマおよび型安全な TypeScript リゾルバは以下の通りでございます。\n\n{comp_c['graphql_prisma']}\n\nご確認のほどよろしくお願い申し上げます。"
                _add_ev_sft(make_sft_row(lib, SYS_WEB_KEIGO, pr, ans, "ja", "typescript", "eval_graphql_ts_keigo"))

    print(f"[V7-EVAL-BUILT] SFT_eval=+{len(new_sft_eval)}, DPO_eval=+{len(new_dpo_eval)}, RL_eval=+{len(new_rl_eval)}")

    # ── STEP B: Build NEW TRAIN rows (+7,500 SFT, +1,600 DPO, +600 RL) ──
    new_sft_train, new_dpo_train, new_rl_train = [], [], []
    sft_p = Counter()
    dpo_p = Counter()
    rl_p = Counter()

    def _add_tr_sft(row, pillar: str, cap: int):
        if not row or sft_p[pillar] >= cap:
            return False
        pk = norm_sft_prompt(row["text"])
        if not pk or pk in sft_seen or pk in global_eval_keys:
            return False
        sft_seen.add(pk)
        new_sft_train.append(row)
        sft_p[pillar] += 1
        return True

    def _add_tr_dpo(row, pillar: str, cap: int):
        if not row or dpo_p[pillar] >= cap:
            return False
        pk = norm_key(row["prompt"])
        if not pk or pk in global_eval_keys:
            return False
        pair_k = (pk, norm_key(row["chosen"]), norm_key(row["rejected"]))
        if pair_k in dpo_pair_seen:
            return False
        dpo_pair_seen.add(pair_k)
        new_dpo_train.append(row)
        dpo_p[pillar] += 1
        return True

    def _add_tr_rl(row, pillar: str, cap: int):
        if not row or rl_p[pillar] >= cap:
            return False
        pk = norm_key(row["prompt"])
        if not pk or pk in rl_seen or pk in global_eval_keys:
            return False
        rl_seen.add(pk)
        new_rl_train.append(row)
        rl_p[pillar] += 1
        return True

    # ── 1. Inject Authentic Harvested OSS Rows Across Pillars 1, 2, 3, 4, 5, 6! ──
    # Pillar 1: Real OSS Paired `.module.css`/`.css` <-> `.tsx` (`~1,100` real OSS rows + `~900` parametric responsive/dark-mode/grid contracts = `2,000`)
    for idx, (slug, cp, cc, tp, tc) in enumerate(train_oss.get("paired_css_tsx", [])):
        if sft_p["p1_css3_and_paired_tsx"] >= 1150:
            break
        b_css, b_tsx = os.path.basename(cp), os.path.basename(tp)
        if idx % 3 == 0:
            pr = f"Given the following TypeScript/TSX component `{b_tsx}` (from `{slug}`), write its companion `{b_css}` stylesheet defining every referenced class and layout rule cleanly:\n\n```tsx\n{tc}\n```"
            ans = f"```css\n{cc}\n```"
            _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, ans, "en", "css", "oss_tsx_to_css"), "p1_css3_and_paired_tsx", 2000)
        elif idx % 3 == 1:
            pr = f"Given the stylesheet `{b_css}` (`{cp}` in `{slug}`), implement the matching typed React TSX component `{b_tsx}`:\n\n```css\n{cc}\n```"
            ans = f"```tsx\n{tc}\n```"
            _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, ans, "en", "tsx", "oss_css_to_tsx"), "p1_css3_and_paired_tsx", 2000)
        else:
            pr = f"恐れ入りますが、`{slug}` の `{b_tsx}` に対応する `{b_css}` スタイルシートをご提示いただけますでしょうか。\n\n```tsx\n{tc}\n```"
            ans = f"かしこまりました。`{b_tsx}` に対応する `{b_css}` の実装は以下の通りでございます。\n\n```css\n{cc}\n```"
            _add_tr_sft(make_sft_row(lib, SYS_WEB_KEIGO, pr, ans, "ja", "css", "oss_tsx_to_css_keigo"), "p1_css3_and_paired_tsx", 2000)

    # Standalone production `.css` rules in Pillar 1 (`~350` real OSS stylesheets)
    for idx, (slug, cp, cc) in enumerate(train_oss.get("css", [])):
        if sft_p["p1_css3_and_paired_tsx"] >= 1480:
            break
        selectors = re.findall(r"(\.[A-Za-z_][\w-]*)", cc)
        if len(selectors) < 2:
            continue
        sel_preview = ", ".join(dict.fromkeys(selectors[:5]))
        pr = f"Write a clean, production-ready CSS stylesheet (`{cp}` for `{slug}`) covering selectors `{sel_preview}` with proper spacing, layout, and state rules."
        ans = f"```css\n{cc}\n```"
        _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, ans, "en", "css", "oss_standalone_css"), "p1_css3_and_paired_tsx", 2000)

    # Pillar 2: Real Tailwind TSX components (`~650` real OSS + `~750` bidirectional CSS<->Tailwind conversions = `1,400`)
    for idx, (slug, tp, tc) in enumerate(train_oss.get("tailwind_tsx", [])):
        if sft_p["p2_tailwind_bidirectional"] >= 650:
            break
        b_tsx = os.path.basename(tp)
        if idx % 2 == 0:
            pr = f"Implement the `{b_tsx}` React TypeScript component (`{tp}` in `{slug}`) styled with Tailwind CSS utility classes and clean TypeScript props."
            ans = f"```tsx\n{tc}\n```"
            _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, ans, "en", "tsx", "oss_tailwind_tsx"), "p2_tailwind_bidirectional", 1400)
        else:
            pr = f"Tailwind CSS と TypeScript（TSX）を用いて、`{slug}` の `{b_tsx}`（`{tp}`）コンポーネントを実装してください。"
            ans = f"```tsx\n{tc}\n```"
            _add_tr_sft(make_sft_row(lib, SYS_WEB_JA, pr, ans, "ja", "tsx", "oss_tailwind_tsx_ja"), "p2_tailwind_bidirectional", 1400)

    # Pillar 3: Real SCSS & CSS-in-JS (`~900` total)
    for idx, (slug, cp, cc) in enumerate(train_oss.get("scss", [])):
        if sft_p["p3_scss_and_cssinjs"] >= 420:
            break
        pr = f"Write the modular SCSS stylesheet `{cp}` (for `{slug}`) using clean nesting, variables, and reusable rules."
        ans = f"```scss\n{cc}\n```"
        _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, ans, "en", "scss", "oss_scss"), "p3_scss_and_cssinjs", 900)

    for idx, (slug, tp, tc) in enumerate(train_oss.get("css_in_js", [])):
        if sft_p["p3_scss_and_cssinjs"] >= 760:
            break
        pr = f"Implement the typed CSS-in-JS / styled TypeScript component `{tp}` (for `{slug}`) with theme-safe styling."
        ans = f"```tsx\n{tc}\n```"
        _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, ans, "en", "tsx", "oss_css_in_js"), "p3_scss_and_cssinjs", 900)

    # Pillar 4: Real HTML5, ARIA a11y TSX, & Clean Vector SVG (`~900` total)
    for idx, (slug, tp, tc) in enumerate(train_oss.get("a11y_tsx", [])):
        if sft_p["p4_html5_a11y_svg"] >= 450:
            break
        pr = f"Implement an accessible React TypeScript component `{tp}` (`{slug}`) adhering to WAI-ARIA attributes and keyboard interaction patterns."
        ans = f"```tsx\n{tc}\n```"
        _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, ans, "en", "tsx", "oss_a11y_tsx"), "p4_html5_a11y_svg", 900)

    for idx, (slug, hp, hc) in enumerate(train_oss.get("html", [])):
        if sft_p["p4_html5_a11y_svg"] >= 680:
            break
        pr = f"Provide the clean, standards-compliant HTML5 document `{hp}` (`{slug}`)."
        ans = f"```html\n{hc}\n```"
        _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, ans, "en", "html", "oss_html5"), "p4_html5_a11y_svg", 900)

    for idx, (slug, sp, sc) in enumerate(train_oss.get("svg", [])):
        if sft_p["p4_html5_a11y_svg"] >= 900:
            break
        icon_comp = re.sub(r"[^A-Za-z0-9]", " ", os.path.splitext(os.path.basename(sp))[0]).title().replace(" ", "")
        if not icon_comp or not icon_comp[0].isalpha():
            icon_comp = f"VectorIcon{idx}"
        icon_comp = f"{icon_comp}Icon"
        pr = f"Wrap the `{os.path.basename(sp)}` vector graphic (`{sp}` from `{slug}`) into an accessible, typed React TSX SVG icon component `{icon_comp}` supporting `label` and `aria-hidden`."
        ans = (
            f"```svg\n{sc}\n```\n\n"
            f"```tsx\n"
            f"import React from 'react';\n\n"
            f"export interface {icon_comp}Props {{\n"
            f"  size?: number;\n"
            f"  label?: string;\n"
            f"}}\n\n"
            f"export function {icon_comp}({{ size = 20, label }}: {icon_comp}Props): JSX.Element {{\n"
            f"  return (\n"
            f"    <span\n"
            f"      style={{{{ display: 'inline-flex', width: size, height: size }}}}\n"
            f"      role={{label ? 'img' : undefined}}\n"
            f"      aria-label={{label}}\n"
            f"      aria-hidden={{label ? undefined : true}}\n"
            f"    />\n"
            f"  );\n"
            f"}}\n```"
        )
        _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, ans, "en", "tsx", "oss_svg_tsx"), "p4_html5_a11y_svg", 900)

    # Pillar 5: Real `tsconfig.json` (`~300`) + JS->Strict TS + Zod + GraphQL/Prisma/SQL (`~900` = `1,200` total)
    for idx, (slug, cfg_p, cfg_c) in enumerate(train_oss.get("tsconfig", [])):
        if sft_p["p5_ts_companions"] >= 280:
            break
        pr = f"Write the `tsconfig.json` configuration (`{cfg_p}` in `{slug}`) specifying compiler options and module resolution cleanly."
        ans = f"```json\n{cfg_c}\n```"
        _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, ans, "en", "json", "oss_tsconfig"), "p5_ts_companions", 1200)

    # Pillar 6: Real permissive multi-file Web/CSS/TSX/Schema PR unified diffs (`~420` real PRs + `~680` multi-file CSS+TSX patches & honorific reviews = `1,100`)
    for idx, (repo, prob, patch, _) in enumerate(train_oss.get("real_prs", [])):
        if sft_p["p6_multifile_diff_and_review"] >= 450:
            break
        pr = f"Repository: `{repo}`\n\nProduce a minimal, accurate `unified diff` patch to resolve the following web/CSS/TypeScript issue:\n\n{prob}"
        ans = f"```diff\n{patch}\n```"
        _add_tr_sft(make_sft_row(lib, SYS_PATCH_EN, pr, ans, "en", "tsx", "oss_web_pr_diff"), "p6_multifile_diff_and_review", 1100)

    # ── 2. Fill Exact Remaining Quotas Across SFT, DPO, and RL with Verifiable Parametric Contracts ──
    for i in range(6000):
        c = build_paired_tsx_css_case(i)
        comp_c = build_companion_ts_case(i)
        mod_tag = f"module-{100 + i}"

        # Top up Pillar 1 (`2,000`): Responsive CSS3 + Paired `.tsx` + `.module.css` (EN, JA, & Business Keigo)
        if sft_p["p1_css3_and_paired_tsx"] < 2000:
            if i % 3 == 0:
                pr = (
                    f"[{mod_tag}] Implement `{c['comp']}.module.css` and `{c['comp']}.tsx` for a responsive, accessible {c['desc_en']}. "
                    f"Include CSS custom properties (`var({c['v_bg']})`), fluid `clamp()` spacing, `:focus-visible`, `@media (prefers-color-scheme: dark)`, "
                    f"and a mobile breakpoint at `@media (max-width: {c['bp']})`."
                )
                ans = f"```css\n{c['css']}\n```\n\n```tsx\n{c['tsx']}\n```"
                _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, ans, "en", "css", "paired_css3_tsx_en"), "p1_css3_and_paired_tsx", 2000)
            elif i % 3 == 1:
                pr = (
                    f"[{mod_tag}] 恐れ入りますが、レスポンシブかつダークモード・キーボードフォーカス（`:focus-visible`）に対応した「{c['desc_ja']}」用の "
                    f"`{c['comp']}.module.css` と `{c['comp']}.tsx` をビジネス敬語でご提示いただけますでしょうか（ブレークポイント：`{c['bp']}`）。"
                )
                ans = (
                    f"かしこまりました。ダークモードおよびアクセシビリティ（`:focus-visible`・`aria-label`）に対応いたしました "
                    f"`{c['comp']}.module.css` と `{c['comp']}.tsx` を以下にご提示申し上げます。\n\n"
                    f"```css\n{c['css']}\n```\n\n```tsx\n{c['tsx']}\n```\n\n"
                    f"ご確認のほどよろしくお願い申し上げます。"
                )
                _add_tr_sft(make_sft_row(lib, SYS_WEB_KEIGO, pr, ans, "ja", "css", "paired_css3_tsx_keigo"), "p1_css3_and_paired_tsx", 2000)
            else:
                # Standalone modern CSS3 with @container & @keyframes
                css_only = (
                    f"@keyframes {c['cls_root']}FadeIn {{\n"
                    f"  from {{ opacity: 0; transform: translateY(4px); }}\n"
                    f"  to {{ opacity: 1; transform: translateY(0); }}\n"
                    f"}}\n\n"
                    f".{c['cls_root']}Wrapper {{\n"
                    f"  container-type: inline-size;\n"
                    f"}}\n\n"
                    f"{c['css']}\n\n"
                    f"@container (max-width: 420px) {{\n"
                    f"  .{c['cls_root']} {{\n"
                    f"    padding: 8px;\n"
                    f"  }}\n"
                    f"}}\n\n"
                    f"@media (prefers-reduced-motion: no-preference) {{\n"
                    f"  .{c['cls_root']} {{\n"
                    f"    animation: {c['cls_root']}FadeIn 180ms ease-out;\n"
                    f"  }}\n"
                    f"}}"
                )
                pr = f"[{mod_tag}] Write a modern CSS3 stylesheet for `.{c['cls_root']}` combining `@container` inline-size queries, `@keyframes` entrance motion gated by `prefers-reduced-motion`, dark mode variables, and `:focus-visible`."
                _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, f"```css\n{css_only}\n```", "en", "css", "modern_css3_container_keyframes"), "p1_css3_and_paired_tsx", 2000)

        # Top up Pillar 2 (`1,400`): Bidirectional Tailwind <-> CSS Module conversion
        if sft_p["p2_tailwind_bidirectional"] < 1400:
            if i % 2 == 0:
                pr = f"[{mod_tag}] Convert this CSS Module + React TSX component (`{c['comp']}`) into a single-file Tailwind CSS React TSX component preserving dark mode, responsive breakpoints, and focus-visible rings:\n\n```css\n{c['css']}\n```\n\n```tsx\n{c['tsx']}\n```"
                _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, f"```tsx\n{c['tw_tsx']}\n```", "en", "tsx", "css_module_to_tailwind"), "p2_tailwind_bidirectional", 1400)
            else:
                pr = f"[{mod_tag}] 次の Tailwind CSS で書かれた `{c['comp']}` TSX コンポーネントを、保守性の高い `{c['comp']}.module.css`（CSS変数・ダークモード対応）と TSX に分離・リファクタリングしてください:\n\n```tsx\n{c['tw_tsx']}\n```"
                _add_tr_sft(make_sft_row(lib, SYS_WEB_JA, pr, f"```css\n{c['css']}\n```\n\n```tsx\n{c['tsx']}\n```", "ja", "css", "tailwind_to_css_module_ja"), "p2_tailwind_bidirectional", 1400)

        # Top up Pillar 3 (`900`): SCSS `@mixin` -> CSS Modules migration
        if sft_p["p3_scss_and_cssinjs"] < 900:
            scss_src = (
                f"$radius-{i % 9}: 12px;\n"
                f"@mixin focus-ring($color: #2563eb) {{\n"
                f"  &:focus-visible {{\n"
                f"    outline: 2px solid $color;\n"
                f"    outline-offset: 2px;\n"
                f"  }}\n"
                f"}}\n\n"
                f".{c['cls_root']} {{\n"
                f"  border-radius: $radius-{i % 9};\n"
                f"  @include focus-ring(var(--focus-ring, #2563eb));\n"
                f"  &__title {{\n"
                f"    font-weight: 600;\n"
                f"    margin: 0;\n"
                f"  }}\n"
                f"}}"
            )
            pr = f"[{mod_tag}] Write a modular SCSS stylesheet for `.{c['cls_root']}` using a reusable `@mixin focus-ring`, SCSS variable `$radius-{i % 9}`, and nested BEM `&__title` selector."
            _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, f"```scss\n{scss_src}\n```", "en", "scss", "scss_mixin_bem"), "p3_scss_and_cssinjs", 900)

        # Top up Pillar 5 (`1,200`): JS->Strict TS + Zod + GraphQL/Prisma/SQL
        if sft_p["p5_ts_companions"] < 1200:
            if i % 2 == 0:
                pr = f"[{mod_tag}] Migrate this untyped JavaScript data-access helper for `{comp_c['ent']}` (`{comp_c['tbl']}`) to strict TypeScript (zero `any`) with runtime Zod row validation (`z.infer`) and parameterized SQL:\n\n```javascript\n{comp_c['js_legacy']}\n```"
                _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, f"```typescript\n{comp_c['ts_strict']}\n```", "en", "typescript", "js_to_strict_ts_zod_sql"), "p5_ts_companions", 1200)
            else:
                pr = f"[{mod_tag}] Define the GraphQL SDL schema and strongly typed TypeScript repository resolver for `{comp_c['ent']}` (default limit `{comp_c['limit_val']}`, clamped to `1..100`)."
                _add_tr_sft(make_sft_row(lib, SYS_WEB_EN, pr, comp_c["graphql_prisma"], "en", "typescript", "graphql_sdl_ts_resolver"), "p5_ts_companions", 1200)

        # Top up Pillar 6 (`1,100`): Multi-File `.module.css` + `.tsx` Unified Diff Patching & Polite/Honorific CSS+TSX Bug Review
        if sft_p["p6_multifile_diff_and_review"] < 1100:
            if i % 2 == 0:
                pr = (
                    f"[{mod_tag}] Produce a minimal multi-file `unified diff` patch across `src/components/{c['comp']}.module.css` and "
                    f"`src/components/{c['comp']}.tsx` to fix keyboard accessibility: remove `outline: none;`, add `box-sizing: border-box;` and `:focus-visible` outline, "
                    f"and replace the non-semantic `<div>` with `<section aria-label={{title}} tabIndex={{0}}>`."
                )
                _add_tr_sft(make_sft_row(lib, SYS_PATCH_EN, pr, f"```diff\n{c['diff']}\n```", "en", "tsx", "multifile_css_tsx_diff"), "p6_multifile_diff_and_review", 1100)
            else:
                pr = (
                    f"[{mod_tag}] 恐れ入りますが、以下の `{c['comp']}.module.css` と `{c['comp']}.tsx` におけるアクセシビリティおよびレイアウト上の問題点をビジネス敬語でご指摘いただき、修正後のコードをご提示いただけますでしょうか。\n\n"
                    f"```css\n.{c['cls_root']} {{ width: 1200px; outline: none !important; }}\n```\n\n"
                    f"```tsx\nexport function {c['comp']}({{ title }}: any) {{ return <div className={{styles.{c['cls_root']}}}>{{title}}</div>; }}\n```"
                )
                ans = (
                    f"ご提示いただいた `{c['comp']}` の CSS および TSX コードを拝見いたしました。\n"
                    f"主な改善点は以下の3点でございます。\n"
                    f"1. 固定幅 `width: 1200px` によりモバイル画面で横スクロールが発生するため、レスポンシブな Grid/Flex と `@media` ブレークポイントへ改めます。\n"
                    f"2. `outline: none !important` はキーボード操作時のフォーカス視認性を損なうため削除し、`:focus-visible` を設定いたします。\n"
                    f"3. TSX の `any` 型を排除して明示的な `{c['comp']}Props` インターフェースを定義し、`aria-label` を持つ `<section>` 要素へ修正いたします。\n\n"
                    f"修正後のコードは以下の通りでございます。\n\n"
                    f"```css\n{c['css']}\n```\n\n```tsx\n{c['tsx']}\n```\n\n"
                    f"お手数をおかけいたしますが、ご確認のほどよろしくお願い申し上げます。"
                )
                _add_tr_sft(make_sft_row(lib, SYS_WEB_KEIGO, pr, ans, "ja", "tsx", "css_tsx_review_keigo"), "p6_multifile_diff_and_review", 1100)

        # ── DPO Contrastive Pairs (`+1,600` total across 4 pillars, length-balanced!) ──
        if dpo_p["dpo_selector_binding"] < 450:
            pr = f"[{mod_tag}] Implement `{c['comp']}.module.css` and `{c['comp']}.tsx` with exact CSS Module class bindings and `:focus-visible` accessibility."
            good = f"```css\n{c['css']}\n```\n\n```tsx\n{c['tsx']}\n```"
            bad_tsx = c["tsx"].replace(f"styles.{c['cls_title']}", "styles.unmatchedHeadingClass").replace(f"styles.{c['cls_meta']}", "styles.deadSubtitleClass")
            bad = f"```css\n{c['css']}\n```\n\n```tsx\n{bad_tsx}\n```"
            _add_tr_dpo(make_dpo_row(lib, SYS_WEB_EN, pr, good, bad, "en", "tsx_css_selector_binding", "dpo_selector_bind"), "dpo_selector_binding", 450)

        if dpo_p["dpo_responsive_a11y_css"] < 450 and i % 2 == 1:
            pr = f"[{mod_tag}] Write a responsive, dark-mode-ready, keyboard-accessible stylesheet `{c['comp']}.module.css` for `.{c['cls_root']}`."
            good = f"```css\n{c['css']}\n```"
            anti_css = (
                c["css"]
                .replace("box-sizing: border-box;", "width: 1180px !important;")
                .replace("outline: 2px solid var(--focus-ring, #2563eb);", "outline: none !important;")
                .replace(":focus-visible", ":focus")
                .replace("overflow-wrap: anywhere;", "white-space: nowrap !important;")
            )
            bad = f"```css\n{anti_css}\n```"
            _add_tr_dpo(make_dpo_row(lib, SYS_WEB_EN, pr, good, bad, "en", "responsive_a11y_css3", "dpo_css_antipattern"), "dpo_responsive_a11y_css", 450)

        if dpo_p["dpo_multifile_diff"] < 350 and i % 3 == 0:
            pr = f"[{mod_tag}] Output a valid multi-file `unified diff` patch updating `{c['comp']}.module.css` (`:focus-visible`, `box-sizing: border-box;`) and `{c['comp']}.tsx` (`<section>`, `aria-label`)."
            good = f"```diff\n{c['diff']}\n```"
            bad_diff = c["diff"].replace("@@ -1,4 +1,9 @@", "@@ -1,19 +1,4 @@").replace("aria-label={title}", "")
            bad = f"```diff\n{bad_diff}\n```"
            _add_tr_dpo(make_dpo_row(lib, SYS_PATCH_EN, pr, good, bad, "en", "multifile_diff_integrity", "dpo_diff_hunk"), "dpo_multifile_diff", 350)

        if dpo_p["dpo_strict_ts_zod_sql"] < 350 and i % 3 == 1:
            pr = f"[{mod_tag}] Migrate `fetchActive{comp_c['ent']}s` (`{comp_c['tbl']}`) to strict TypeScript with Zod validation and parameterized SQL:\n\n```javascript\n{comp_c['js_legacy']}\n```"
            good = f"```typescript\n{comp_c['ts_strict']}\n```"
            bad_ts = (
                comp_c["ts_strict"]
                .replace(": QueryExecutor", ": any")
                .replace(f": Promise<{comp_c['ent']}Summary[]>", ": Promise<any>")
                .replace("WHERE ", "/* @ts-ignore */ WHERE ")
            )
            bad = f"```typescript\n{bad_ts}\n```"
            _add_tr_dpo(make_dpo_row(lib, SYS_WEB_EN, pr, good, bad, "en", "strict_ts_no_any", "dpo_strict_ts"), "dpo_strict_ts_zod_sql", 350)

        # ── RL Verifiable Contracts (`+600` total across 4 submodes of `web-ts-css-v1`) ──
        if rl_p["rl_tsx_css_pair"] < 200 and i % 4 == 0:
            pr = (
                f"[{mod_tag}] Implement `{c['comp']}.module.css` (` ```css `) and `{c['comp']}.tsx` (` ```tsx `) for a {c['desc_en']}.\n"
                f"- CSS must define `.{c['cls_root']}`, `.{c['cls_title']}`, `.{c['cls_meta']}`, `:focus-visible`, `@media (prefers-color-scheme: dark)`, and `@media (max-width: {c['bp']})` (no `!important`, no `outline: none`).\n"
                f"- TSX must export `{c['comp']}` (no `any`), bind every `styles.*` selector to defined CSS classes, and set `aria-label`."
            )
            exp = f"```css\n{c['css']}\n```\n\n```tsx\n{c['tsx']}\n```"
            spec = {
                "submode": "tsx_css_pair",
                "require_css_tokens": [f".{c['cls_root']}", ":focus-visible", "@media (prefers-color-scheme: dark)", f"@media (max-width: {c['bp']})"],
                "require_tsx_tokens": [f"export function {c['comp']}", "aria-label"],
                "forbid_patterns": ["outline: none"],
            }
            _add_tr_rl(make_rl_row(lib, SYS_WEB_EN, pr, spec, exp, "en", "rl_tsx_css_pair"), "rl_tsx_css_pair", 200)

        if rl_p["rl_css_contract"] < 160 and i % 4 == 1:
            pr = (
                f"[{mod_tag}] Write a valid CSS3 stylesheet (` ```css `) for `.{c['cls_root']}` and `.{c['cls_title']}` that uses `box-sizing: border-box;`, "
                f"`clamp(`, CSS custom property `var({c['v_bg']}`, `:focus-visible`, `@media (prefers-color-scheme: dark)`, and `@media (max-width: {c['bp']})` without `!important` or `outline: none`."
            )
            exp = f"```css\n{c['css']}\n```"
            spec = {
                "submode": "css_contract",
                "min_decls": 6,
                "forbid_important": True,
                "require_tokens": [f".{c['cls_root']}", "box-sizing: border-box", "clamp(", f"var({c['v_bg']}", ":focus-visible", "@media (prefers-color-scheme: dark)", f"@media (max-width: {c['bp']})"],
                "forbid_patterns": ["outline: none"],
            }
            _add_tr_rl(make_rl_row(lib, SYS_WEB_EN, pr, spec, exp, "en", "rl_css_contract"), "rl_css_contract", 160)

        if rl_p["rl_multifile_diff"] < 140 and i % 4 == 2:
            pr = (
                f"[{mod_tag}] Produce a mathematically valid two-file `unified diff` patch (` ```diff `) across `src/components/{c['comp']}.module.css` and `src/components/{c['comp']}.tsx`:\n"
                f"- In `{c['comp']}.module.css`: remove `outline: none;`, add `box-sizing: border-box;`, `border-radius:`, and `.{c['cls_root']}:focus-visible`.\n"
                f"- In `{c['comp']}.tsx`: replace `<div className={{styles.{c['cls_root']}}}>{{title}}</div>` with `<section className={{styles.{c['cls_root']}}} aria-label={{title}} tabIndex={{0}}>{{title}}</section>`.\n"
                f"Context before change:\n"
                f"`src/components/{c['comp']}.module.css` (lines 1-6):\n"
                f"```css\n.{c['cls_root']} {{\n  gap: {SPACING_TOKENS[(i // (len(UI_COMPONENTS) * len(LAYOUT_MODES))) % len(SPACING_TOKENS)][0]};\n  outline: none;\n}}\n```\n"
                f"`src/components/{c['comp']}.tsx` (lines 4-6):\n"
                f"```tsx\nexport function {c['comp']}({{ title }}: {{ title: string }}): JSX.Element {{\n  return <div className={{styles.{c['cls_root']}}}>{{title}}</div>;\n}}\n```"
            )
            exp = f"```diff\n{c['diff']}\n```"
            spec = {
                "submode": "multifile_diff",
                "min_files": 2,
                "require_exts": [".css", ".tsx"],
                "require_added": ["box-sizing: border-box;", ":focus-visible", "aria-label={title}"],
                "require_removed": ["outline: none;"],
            }
            _add_tr_rl(make_rl_row(lib, SYS_PATCH_EN, pr, spec, exp, "en", "rl_multifile_diff"), "rl_multifile_diff", 140)

        if rl_p["rl_json_config"] < 100 and i % 4 == 3:
            alias_ns = f"@app/{c['comp'].lower()}-{i % 50}"
            target_es = "ES2022" if (i % 2 == 0) else "ES2023"
            strict_cfg = {
                "compilerOptions": {
                    "target": target_es,
                    "module": "ESNext",
                    "moduleResolution": "bundler",
                    "jsx": "react-jsx",
                    "strict": True,
                    "noImplicitOverride": True,
                    "noUncheckedIndexedAccess": True,
                    "isolatedModules": True,
                    "baseUrl": ".",
                    "paths": {f"{alias_ns}/*": [f"packages/{c['comp'].lower()}/*"]},
                },
                "include": ["src", "packages"],
            }
            pr = (
                f"[{mod_tag}] Generate a strict JSON `tsconfig.json` (` ```json `) with `target` set to `\"{target_es}\"`, "
                f"`module` `\"ESNext\"`, `moduleResolution` `\"bundler\"`, `jsx` `\"react-jsx\"`, `strict: true`, "
                f"`noImplicitOverride: true`, `noUncheckedIndexedAccess: true`, and `isolatedModules: true`."
            )
            exp = f"```json\n{json.dumps(strict_cfg, indent=2)}\n```"
            spec = {
                "submode": "json_config",
                "require_kv": {
                    "compilerOptions.target": target_es,
                    "compilerOptions.module": "ESNext",
                    "compilerOptions.moduleResolution": "bundler",
                    "compilerOptions.jsx": "react-jsx",
                    "compilerOptions.strict": True,
                    "compilerOptions.noImplicitOverride": True,
                    "compilerOptions.noUncheckedIndexedAccess": True,
                    "compilerOptions.isolatedModules": True,
                },
            }
            _add_tr_rl(make_rl_row(lib, SYS_WEB_EN, pr, spec, exp, "en", "rl_tsconfig_json"), "rl_json_config", 100)

        if (
            sum(sft_p.values()) >= 7500
            and sum(dpo_p.values()) >= 1600
            and sum(rl_p.values()) >= 600
        ):
            break

    print(f"[V7-SFT-PILLARS] total=+{len(new_sft_train):,} -> {dict(sft_p)}")
    print(f"[V7-DPO-PILLARS] total=+{len(new_dpo_train):,} -> {dict(dpo_p)}")
    print(f"[V7-RL-PILLARS]  total=+{len(new_rl_train):,} -> {dict(rl_p)}")

    # ── STEP C: Merge, Shuffle, Write Mode A + Eval Bucket + Mode B + Manifests + SHA256SUMS ──
    final_sft_eval = base_sft_eval + new_sft_eval
    final_dpo_eval = base_dpo_eval + new_dpo_eval
    final_rl_eval = base_rl_eval + new_rl_eval

    final_sft_train = base_sft_train + new_sft_train
    final_dpo_train = base_dpo_train + new_dpo_train
    final_rl_train = base_rl_train + new_rl_train

    rng.shuffle(final_sft_train)
    rng.shuffle(final_dpo_train)
    rng.shuffle(final_rl_train)

    write_jsonl_atomic(SFT_DIR / "eval.jsonl", final_sft_eval)
    write_jsonl_atomic(DPO_DIR / "eval.jsonl", final_dpo_eval)
    write_jsonl_atomic(RL_DIR / "eval.jsonl", final_rl_eval)
    write_jsonl_atomic(RL_DIR / "eval_buckets/eval_web_ts_css.jsonl", new_rl_eval)

    write_jsonl_atomic(SFT_DIR / "train.jsonl", final_sft_train)
    sm = json.loads((SFT_DIR / "manifest.json").read_text(encoding="utf-8"))
    sm["rows"] = {"eval": len(final_sft_eval), "train": len(final_sft_train)}
    sm["v5_multiscale"]["version"] = "7.0_css_ts_ecosystem_and_honorific_sealed"
    sm["v5_multiscale"]["total_bpe_tokens_1ep"] = sum(int(r["tok_bpe"]) for r in final_sft_train)
    sm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in final_sft_train))
    sm["v5_multiscale"]["families"] = dict(Counter(str(r.get("family") or "general") for r in final_sft_train))
    sm["v7_web_ts_css_addon"] = {"added_train": len(new_sft_train), "added_eval": len(new_sft_eval), "pillars": dict(sft_p)}
    (SFT_DIR / "manifest.json").write_text(json.dumps(sm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (SFT_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(SFT_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(SFT_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    write_jsonl_atomic(DPO_DIR / "train.jsonl", final_dpo_train)
    dm = json.loads((DPO_DIR / "manifest.json").read_text(encoding="utf-8"))
    dm["rows"] = {"eval": len(final_dpo_eval), "train": len(final_dpo_train)}
    dm["v5_multiscale"]["version"] = "7.0_css_ts_ecosystem_and_honorific_sealed"
    dm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in final_dpo_train))
    dm["v7_web_ts_css_addon"] = {"added_train": len(new_dpo_train), "added_eval": len(new_dpo_eval), "pillars": dict(dpo_p)}
    (DPO_DIR / "manifest.json").write_text(json.dumps(dm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (DPO_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(DPO_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(DPO_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    write_jsonl_atomic(RL_DIR / "train.jsonl", final_rl_train)
    rm = json.loads((RL_DIR / "manifest.json").read_text(encoding="utf-8"))
    rm["rows"] = {"eval": len(final_rl_eval), "train": len(final_rl_train)}
    rm["v5_multiscale"]["version"] = "7.0_css_ts_ecosystem_and_honorific_sealed"
    rm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in final_rl_train))
    rm["v7_web_ts_css_addon"] = {
        "added_train": len(new_rl_train),
        "added_eval": len(new_rl_eval),
        "pillars": dict(rl_p),
        "eval_bucket": "eval_buckets/eval_web_ts_css.jsonl",
    }
    (RL_DIR / "manifest.json").write_text(json.dumps(rm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (RL_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(RL_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(RL_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    # Refresh Mode B (`posttrain_mode_b/`) atomically
    sft_long = [r for r in final_sft_train if r["len_tier"] in ("1024", "2048")]
    sft_short_fam = defaultdict(list)
    for r in final_sft_train:
        if r["len_tier"] == "512":
            sft_short_fam[str(r.get("family") or "general")].append(r)
    rep_target = int(round(len(sft_long) * 0.43))
    tot_sh = sum(len(v) for v in sft_short_fam.values())
    sft_rep = []
    for fk, lst in sft_short_fam.items():
        rng.shuffle(lst)
        sft_rep.extend(lst[: max(50, int(round(rep_target * (len(lst) / max(1, tot_sh)))))])
    mb_sft = sft_long + sft_rep
    rng.shuffle(mb_sft)

    dpo_long = [r for r in final_dpo_train if r["len_tier"] in ("1024", "2048")]
    dpo_short = [r for r in final_dpo_train if r["len_tier"] == "512"]
    rng.shuffle(dpo_short)
    mb_dpo = dpo_long + dpo_short[: int(round(len(dpo_long) * 0.43))]
    rng.shuffle(mb_dpo)

    rl_long = [r for r in final_rl_train if r["len_tier"] in ("1024", "2048")]
    rl_short = [r for r in final_rl_train if r["len_tier"] == "512"]
    rng.shuffle(rl_short)
    mb_rl = rl_long + rl_short[:3800]
    rng.shuffle(mb_rl)

    for sub, rows_mb, eval_mb, mkey in (
        ("sft_long_2048", mb_sft, final_sft_eval, "max_tok_bpe"),
        ("dpo_long_2048", mb_dpo, final_dpo_eval, "max_tok_bpe"),
        ("rl_long_2048", mb_rl, final_rl_eval, "max_prompt_tok_bpe"),
    ):
        mdir = MODE_B_DIR / sub
        tp, ep = mdir / "train.jsonl", mdir / "eval.jsonl"
        write_jsonl_atomic(tp, rows_mb)
        write_jsonl_atomic(ep, eval_mb)
        (mdir / "manifest.json").write_text(
            json.dumps(
                {
                    "version": "7.0_css_ts_ecosystem_and_honorific_sealed",
                    "mode": "Mode B Phase 2 (seq=2048 Long-Context + Balanced Short Replay + CSS/TSX Ecosystem)",
                    "rows": {"train": len(rows_mb), "eval": len(eval_mb)},
                    "exact_bpe_tiers": dict(Counter(r["len_tier"] for r in rows_mb)),
                    mkey: max(int(r["tok_bpe"]) for r in rows_mb),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        (mdir / "SHA256SUMS").write_text(
            f"{sha256_file(tp)}  train.jsonl\n{sha256_file(ep)}  eval.jsonl\n",
            encoding="utf-8",
        )

    print(
        f"[V7-BUILD-DONE] {time.time()-t0:.1f}s | Mode A: SFT={len(final_sft_train):,} (eval={len(final_sft_eval):,}), "
        f"DPO={len(final_dpo_train):,} (eval={len(final_dpo_eval):,}), RL={len(final_rl_train):,} (eval={len(final_rl_eval):,}) | "
        f"Mode B: SFT={len(mb_sft):,}, DPO={len(mb_dpo):,}, RL={len(mb_rl):,}"
    )


if __name__ == "__main__":
    main()
