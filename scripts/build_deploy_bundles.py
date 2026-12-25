#!/usr/bin/env python3
r"""
build_deploy_bundles.py — Assembles 100% self-contained turnkey deployment folders:
  - `deploy_bundles/Mode_A/` (Full Single-Pass seq=2048 Vast.ai Bundle)
  - `deploy_bundles/Mode_B/` (Hybrid Phase-1 Kaggle seq=512 + Phase-2 Vast.ai seq=2048 Long+Replay Bundle)

Uses macOS APFS copy-on-write clones (`cp -Rc` / `cp -c`) so every file inside both folders is a real,
standalone regular file (0 symlinks) while consuming ~0 MB of extra physical SSD blocks.
"""
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLES_ROOT = ROOT / "deploy_bundles"

PROJECT_SRC_DIRS = [
    "bpe",
    "cuda",
    "scripts",
    "transformer",
    "vocab_9",
    "tools",
    "infer_cpp",
    "eval_data",
    "rl_data/ceiling_enja",
]
PROJECT_SRC_FILES = [
    "CMakeLists.txt",
    "config.ini",
    "bpe_v9.bin",
    "config_492m.json",
    "config_500m.json",
    "config_pretrain.json",
]
CRED_FILES = [
    "gdrive_token.json",
    "client_secret_658498396853-ptrpq91qrncr01b1iqpt2j018175qoil.apps.googleusercontent.com.json",
    "suberes-414115-6bf658ff3c3b.json",
]


def apfs_clone(src: Path, dst: Path):
    """Clone file or directory tree via macOS APFS copy-on-write (`cp -Rc` / `cp -c`)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if src.is_dir():
        subprocess.run(["cp", "-Rc", str(src), str(dst)], check=True)
        # Strip any transient __pycache__ or .DS_Store inside cloned code trees
        if src.name in ("scripts", "tools", "bpe", "cuda", "transformer"):
            for p in list(dst.rglob("__pycache__")) + list(dst.rglob(".DS_Store")):
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                elif p.exists():
                    p.unlink(missing_ok=True)
    else:
        subprocess.run(["cp", "-c", str(src), str(dst)], check=True)


def patch_bundle_deploy_sh(src_deploy_sh: Path, dst_deploy_sh: Path):
    text = src_deploy_sh.read_text(encoding="utf-8")
    text = text.replace(
        'PROJECT_ROOT="$(cd "$ROOT/.." && pwd)"',
        'PROJECT_ROOT="$ROOT/project_src"',
    )
    text = text.replace('SFT_LOCAL="$PROJECT_ROOT/sft_train_data"', 'SFT_LOCAL="$ROOT/sft_train_data"')
    text = text.replace('DPO_LOCAL="$PROJECT_ROOT/dpo_train_data"', 'DPO_LOCAL="$ROOT/dpo_train_data"')
    text = text.replace('RL_LOCAL="$PROJECT_ROOT/rl_train_data"', 'RL_LOCAL="$ROOT/rl_train_data"')

    # Make `cmd_all` support automatic Google Drive checkpoint recovery when local checkpoint_latest.zip is omitted,
    # and automatically upload `postdata` when STAGE includes sft, dpo, or rl!
    old_cmd_all = """cmd_all() {
  require_gpu_model
  cmd_check
  [ -f "$CKPT_ZIP" ] || die "checkpoint_latest.zip belum ada di $ROOT (taruh dulu, lalu ulangi ./deploy.sh all)"
  cmd_package
  cmd_source
  cmd_corpus
  cmd_checkpoint
  cmd_build
  cmd_start
  echo; say "GPU interruptible (bid)? pasang on-start script:  ./deploy.sh onstart set"
}"""
    new_cmd_all = """cmd_all() {
  require_gpu_model
  cmd_check
  cmd_package
  cmd_source
  if [[ ",${STAGE:-pretrain}," == *",pretrain,"* ]]; then
    cmd_corpus
  fi
  if [[ ",${STAGE:-pretrain}," == *",sft,"* ]] || [[ ",${STAGE:-pretrain}," == *",dpo,"* ]] || [[ ",${STAGE:-pretrain}," == *",rl,"* ]]; then
    cmd_postdata
  fi
  if [ -f "$CKPT_ZIP" ]; then
    cmd_checkpoint
  else
    say "checkpoint_latest.zip lokal tidak ditaruh di folder ini -> instance Vast.ai akan otomatis menarik checkpoint terbaru dari Google Drive saat start"
  fi
  cmd_build
  cmd_start
  echo; say "GPU interruptible (bid)? pasang on-start script:  ./deploy.sh onstart set"
}"""
    assert old_cmd_all in text, "cmd_all block not found in deploy.sh"
    text = text.replace(old_cmd_all, new_cmd_all)
    dst_deploy_sh.write_text(text, encoding="utf-8")
    os.chmod(dst_deploy_sh, 0o755)


def patch_bundle_env(src_env: Path, dst_env: Path, mode_label: str):
    text = src_env.read_text(encoding="utf-8")
    text = text.replace("GDRIVE_TOKEN_FILE=../gdrive_token.json", "GDRIVE_TOKEN_FILE=./credentials/gdrive_token.json")
    text = text.replace(
        "GDRIVE_CLIENT_SECRET_FILE=../client_secret_658498396853-ptrpq91qrncr01b1iqpt2j018175qoil.apps.googleusercontent.com.json",
        "GDRIVE_CLIENT_SECRET_FILE=./credentials/client_secret_658498396853-ptrpq91qrncr01b1iqpt2j018175qoil.apps.googleusercontent.com.json",
    )
    text = text.replace(
        "GDRIVE_SERVICE_ACCOUNT_FILE=../suberes-414115-6bf658ff3c3b.json",
        "GDRIVE_SERVICE_ACCOUNT_FILE=./credentials/suberes-414115-6bf658ff3c3b.json",
    )
    # Sync pre-training bucket weights to exact active Kaggle continuation weights (+ 10.5B annealing comment)
    old_weights = """TW_W_JA=0.30
TW_W_EN=0.26
TW_W_CODE=0.19
TW_W_MATH=0.14
TW_W_MIXED=0.11"""
    new_weights = """# Bobot aktif lanjutan Kaggle -> 10.5B (code11/resume.py otomatis menambah TS/Go/Py):
TW_W_JA=0.300
TW_W_EN=0.260
TW_W_CODE=0.145
TW_W_MATH=0.140
TW_W_MIXED=0.155
# Jika sudah mencapai >=10.5B token (annealing kunci fakta & translasi EN<->JA), ganti 5 baris di atas menjadi:
# TW_W_JA=0.260
# TW_W_EN=0.220
# TW_W_CODE=0.070
# TW_W_MATH=0.100
# TW_W_MIXED=0.350"""
    if old_weights in text:
        text = text.replace(old_weights, new_weights)
    header_note = f"# [BUNDLE MANDIRI: {mode_label}] Semua file kode, korpus, SFT/DPO/RL, & kredensial sudah lengkap di dalam folder ini.\n"
    dst_env.write_text(header_note + text, encoding="utf-8")


def write_bundle_readme(bdir: Path, mode_name: str, sft_rows: int, dpo_rows: int, rl_rows: int, is_mode_b: bool):
    extra_mb = ""
    if is_mode_b:
        extra_mb = (
            "\n> **Catatan Khusus Mode B (2-Fase Hybrid):**\n"
            "> - Folder `kaggle_phase1_seq512/` berisi slice pendek (`<=512` token) jika Anda ingin menjalankan Fase 1 di Kaggle T4x2 terlebih dahulu.\n"
            "> - Folder `sft_train_data/`, `dpo_train_data/`, dan `rl_train_data/` di root bundle ini berisi data **Fase 2 Vast.ai (`seq=2048` Long-Context + Balanced Short Replay)** lengkap dengan `harness/`.\n"
        )
    content = f"""# Paket Siap Deploy Vast.ai — {mode_name} (`v7.0` Zero-Defect Sealed)

Folder ini **100% mandiri (self-contained)** — seluruh source code C++/CUDA, BPE `vocab_9` (`bpe_v9.bin`), kredensial Google Drive, korpus pre-training v8 (+ `code11` TS/Go/Py + shard CSS/Web `ts_css_web_ecosystem_00.txt`), serta dataset SFT, DPO, dan RL (+ `harness` & 10 `eval_buckets`) sudah berada di dalam folder ini.{extra_mb}

## Isi Lengkap Folder Ini (Apa Saja yang Di-upload ke Vast.ai)

| Komponen di Folder Ini | Ukuran | Perintah Upload Otomatis | Tujuan di Server Vast.ai | Kapan Di-upload? |
| :--- | :---: | :--- | :--- | :--- |
| `source_code.zip` *(dibangun dari `./project_src` + `./credentials`)* | `~3,6 MB` | `./deploy.sh source` | `/workspace/transformer_500m_cuda` | **Selalu** (Pretrain, SFT, DPO, RL) |
| `corpus_pretrain_v8/` *(EN, JA, Math, Mixed, Code + CSS/Web, TS, Go, Py)* | `~30 GB` | `./deploy.sh corpus` | `/workspace/corpus_pretrain_v8` | **Hanya saat lanjut Pre-Training** (`9,0B -> 11,5B`) |
| `sft_train_data/` (`{sft_rows:,}` train + `22.639` eval) | `~820 MB` / `~380 MB` | `./deploy.sh postdata` | `/workspace/sft_train_data` | **Saat Post-Training** (SFT -> DPO -> RL) |
| `dpo_train_data/` (`{dpo_rows:,}` train + `724` eval) | `~200 MB` / `~90 MB` | `./deploy.sh postdata` | `/workspace/dpo_train_data` | **Saat Post-Training** (otomatis bareng `postdata`) |
| `rl_train_data/` (`{rl_rows:,}` train + `1.057` eval + `harness/` + 10 bucket) | `~165 MB` | `./deploy.sh postdata` | `/workspace/rl_train_data` | **Saat Post-Training** (otomatis bareng `postdata`) |
| Checkpoint terbaru (`~9,0B` dari Kaggle/GDrive) | `~4,5 GB` | Otomatis ditarik dari Google Drive oleh Vast.ai *(atau taruh `checkpoint_latest.zip` di sini lalu `./deploy.sh checkpoint`)* | `/workspace/checkpoints` | Saat mulai di instance Vast.ai baru |

---

## Cara Pakai Cepat (Dari Dalam Folder Ini)

### Skenario 1 — Lanjut Sisa Pre-Training (`9,0B -> 11,5B @ seq=2048`)
1. Edit `.env`: isi `SSH_HOST`, `SSH_PORT`, dan `GPU_MODEL` sesuai instance Vast.ai yang disewa, pastikan `STAGE=pretrain` (di `>=9,0B`, trainer otomatis jalan di `seq=2048`).
2. Jalankan:
   ```bash
   ./deploy.sh all
   ```
   *(Jika Anda tidak menaruh `checkpoint_latest.zip` di folder ini, server Vast.ai otomatis mengunduh checkpoint terbaru langsung dari Google Drive Anda dengan kecepatan penuh server!)*
3. Pantau live log:
   ```bash
   ./deploy.sh monitor
   ```

### Skenario 2 — Menjalankan Post-Training (`SFT -> DPO -> RL` @ `seq=2048`)
1. **Tahap SFT + DPO otomatis berurutan:**
   Ubah `STAGE=sft,dpo` di `.env`, lalu jalankan:
   ```bash
   ./deploy.sh source
   ./deploy.sh postdata
   ./deploy.sh build
   ./deploy.sh start
   ```
   *(Atau cukup `./deploy.sh all` — skrip di folder ini sudah otomatis melewati upload korpus 30 GB jika `STAGE=sft,dpo`!)*
2. **Tahap Stage 5 Verifiable RL (`GRPO + KL` dengan 14 Verifier):**
   Setelah `ckpt_dpo_final.safetensors` selesai, ubah `STAGE=rl` di `.env`, lalu jalankan:
   ```bash
   ./deploy.sh start
   ```
"""
    (bdir / "README_DEPLOY.md").write_text(content, encoding="utf-8")


def populate_common_base(bdir: Path, mode_label: str):
    bdir.mkdir(parents=True, exist_ok=True)
    # 1. Clone project_src/
    psrc = bdir / "project_src"
    psrc.mkdir(parents=True, exist_ok=True)
    for rel_d in PROJECT_SRC_DIRS:
        s = ROOT / rel_d
        if s.is_dir():
            apfs_clone(s, psrc / rel_d)
    for rel_f in PROJECT_SRC_FILES:
        s = ROOT / rel_f
        if s.is_file():
            apfs_clone(s, psrc / rel_f)

    # 2. Clone credentials/
    cdir = bdir / "credentials"
    cdir.mkdir(parents=True, exist_ok=True)
    for cf in CRED_FILES:
        s = ROOT / cf
        if s.is_file():
            apfs_clone(s, cdir / cf)

    # 3. Clone vast_deploy support dirs (`remote/`, `tools/`) + patched `deploy.sh` & `.env`
    apfs_clone(ROOT / "vast_deploy/remote", bdir / "remote")
    apfs_clone(ROOT / "vast_deploy/tools", bdir / "tools")
    apfs_clone(ROOT / "vast_deploy/gpu_benchmarks.md", bdir / "gpu_benchmarks.md")
    patch_bundle_deploy_sh(ROOT / "vast_deploy/deploy.sh", bdir / "deploy.sh")
    patch_bundle_env(ROOT / "vast_deploy/.env", bdir / ".env", mode_label)

    # 4. Clone full 30 GB `corpus_pretrain_v8` via zero-space APFS clone!
    apfs_clone(ROOT / "data/corpus_pretrain_v8", bdir / "corpus_pretrain_v8")


def build_mode_b_phase1_512_slice(dst_p1: Path):
    """Extract clean `len_tier == '512'` slices into `Mode_B/kaggle_phase1_seq512/` for optional Kaggle Phase-1."""
    for sub, src_dir in [
        ("sft_512", ROOT / "sft_train_data"),
        ("dpo_512", ROOT / "dpo_train_data"),
        ("rl_512", ROOT / "rl_train_data"),
    ]:
        od = dst_p1 / sub
        od.mkdir(parents=True, exist_ok=True)
        n_kept = 0
        with open(src_dir / "train.jsonl", encoding="utf-8") as fin, open(od / "train.jsonl", "w", encoding="utf-8", newline="\n") as fout:
            for ln in fin:
                if not ln.strip():
                    continue
                if '"len_tier": "512"' in ln or json.loads(ln).get("len_tier") == "512":
                    fout.write(ln)
                    n_kept += 1
        apfs_clone(src_dir / "eval.jsonl", od / "eval.jsonl")
        (od / "manifest.json").write_text(
            json.dumps({"mode": "Mode B Phase 1 (Kaggle T4x2 seq=512 slice)", "train_rows": n_kept}, indent=2) + "\n",
            encoding="utf-8",
        )


def main():
    t0 = time.time()
    BUNDLES_ROOT.mkdir(parents=True, exist_ok=True)

    # ── 1. Assemble `deploy_bundles/Mode_A` ──
    mode_a = BUNDLES_ROOT / "Mode_A"
    print("[BUNDLE] Building deploy_bundles/Mode_A ...")
    populate_common_base(mode_a, "Mode A — Full Single-Pass seq=2048")
    apfs_clone(ROOT / "sft_train_data", mode_a / "sft_train_data")
    apfs_clone(ROOT / "dpo_train_data", mode_a / "dpo_train_data")
    apfs_clone(ROOT / "rl_train_data", mode_a / "rl_train_data")
    write_bundle_readme(mode_a, "Mode A (Full Single-Pass seq=2048)", 511490, 99378, 28232, is_mode_b=False)
    subprocess.run(["./deploy.sh", "package"], cwd=str(mode_a), check=True)

    # ── 2. Assemble `deploy_bundles/Mode_B` ──
    mode_b = BUNDLES_ROOT / "Mode_B"
    print("[BUNDLE] Building deploy_bundles/Mode_B ...")
    populate_common_base(mode_b, "Mode B — Hybrid Phase-2 seq=2048 Long+Replay")
    apfs_clone(ROOT / "posttrain_mode_b/sft_long_2048", mode_b / "sft_train_data")
    apfs_clone(ROOT / "posttrain_mode_b/dpo_long_2048", mode_b / "dpo_train_data")
    # For Mode B RL: start from full `rl_train_data` (so `harness/`, `eval_buckets/`, `benchmark/` are 100% present!)
    # and replace `train.jsonl`, `eval.jsonl`, `manifest.json`, `SHA256SUMS` with `posttrain_mode_b/rl_long_2048/*`!
    apfs_clone(ROOT / "rl_train_data", mode_b / "rl_train_data")
    for fn in ("train.jsonl", "eval.jsonl", "manifest.json", "SHA256SUMS"):
        apfs_clone(ROOT / "posttrain_mode_b/rl_long_2048" / fn, mode_b / "rl_train_data" / fn)

    print("[BUNDLE] Extracting Mode_B/kaggle_phase1_seq512 slice ...")
    build_mode_b_phase1_512_slice(mode_b / "kaggle_phase1_seq512")
    write_bundle_readme(mode_b, "Mode B (Hybrid Kaggle seq=512 + Vast.ai seq=2048)", 186730, 36539, 12839, is_mode_b=True)
    subprocess.run(["./deploy.sh", "package"], cwd=str(mode_b), check=True)

    print(f"[BUNDLE-DONE] Finished in {time.time()-t0:.1f}s -> {mode_a} & {mode_b}")


if __name__ == "__main__":
    main()
