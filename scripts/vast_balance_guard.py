#!/usr/bin/env python3
"""
Low-balance emergency checkpoint guard for Vast.ai Tier A 1.37B training instances.

Polls the Vast.ai user credit API every POLL_SEC seconds. When credit drops
to or below THRESHOLD (default: $0.50, sized for 1.37B save+upload buffer):
  1. Creates <remote_base>/.train_stop and .train_emergency_stop.
  2. Immediately cuts any in-progress upload_gdrive.py & cleans temp upload dirs.
  3. Sends SIGINT to train_pretrain_cuda / train_sft_cuda so it flushes the
     exact latest step checkpoint to disk cleanly (up to --save-deadline seconds).
  4. Atomically promotes pretrain *_final.safetensors -> active checkpoint pair
     (or resolves stage weights for sft/dpo/phone/rl).
  5. Packs checkpoint zip with ZIP_STORED (allowZip64) in CKPT_UPLOAD_TMP /
     remote_base and uploads to Google Drive with remote size verification.
  6. Optionally destroys the configured instance, ONLY after upload succeeds.
"""
import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import urllib.error
import zipfile

VAST_USER_URL = "https://console.vast.ai/api/v0/users/current/"
VAST_INSTANCES_URL = "https://console.vast.ai/api/v0/instances/"
UPLOAD_PROCESS = r"python[0-9.]* +(-[^ ]+ +)*([^ ]*/)?upload_gdrive\.py( |$)"
EMERGENCY_STOP_FILE = ".train_emergency_stop"
USER_AGENT = "vast-balance-guard/2.0"

STAGE_STATE_FILES = {
    "pretrain": "train_state.txt",
    "sft":      "train_state_sft.txt",
    "dpo":      "train_state_dpo.txt",
    "phone":    "train_state_phone.txt",
    "rl":       "train_state_rl.txt",
}
STAGE_OPTIM_FILES = {
    "pretrain": "ckpt_optim.safetensors",
    "sft":      "ckpt_sft_optim.safetensors",
    "dpo":      "ckpt_dpo_optim.safetensors",
    "phone":    "ckpt_phone_optim.safetensors",
    "rl":       "ckpt_rl_optim.safetensors",
}


def now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())


def _env_float(name, default):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name, default):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def log_msg(msg, guard_log, train_log=None, also_train=False):
    line = f"[BALANCE-GUARD] {now_str()} | {msg}"
    print(line, flush=True)
    for path, enabled in ((guard_log, True), (train_log, also_train)):
        if enabled and path:
            try:
                parent = os.path.dirname(path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass


def fetch_credit(api_key, timeout=15):
    req = urllib.request.Request(
        VAST_USER_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": USER_AGENT,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    data = data.get("user") or data
    raw_val = data.get("credit")
    if raw_val is None:
        raw_val = data.get("balance")
    if raw_val is None:
        raise ValueError(f"Missing 'credit'/'balance' in Vast API response: {list(data.keys())}")
    val = float(raw_val)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite credit value from Vast API: {raw_val!r}")
    return val


def destroy_instance(api_key, instance_id):
    if not (instance_id.isascii() and instance_id.isdecimal() and int(instance_id) > 0):
        raise ValueError("Expected a positive Vast instance ID")
    req = urllib.request.Request(
        f"{VAST_INSTANCES_URL}{instance_id}/", method="DELETE",
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": USER_AGENT,
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                status = getattr(resp, "status", 200)
                body = resp.read().decode("utf-8", errors="replace").strip()
                if status == 204 or not body:
                    return
                if json.loads(body).get("success") is True:
                    return
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return  # already gone, e.g. previous request reached Vast but timed out
            if exc.code < 500 and exc.code != 429:
                raise
        except (OSError, ValueError):
            pass
        if attempt < 2:
            time.sleep(2)
    raise RuntimeError("Vast did not confirm instance destruction")


def run_cmd(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def safe_tmux_kill(session_name):
    if not session_name or not shutil.which("tmux"):
        return
    try:
        run_cmd(["tmux", "kill-session", "-t", session_name])
    except OSError:
        pass


def pgrep(pattern):
    r = run_cmd(["pgrep", "-f", pattern])
    return r.returncode == 0 and bool(r.stdout.strip())


def kill_uploads(remote_base, ckpt_dir):
    run_cmd(["pkill", "-9", "-f", UPLOAD_PROCESS])
    tmp_env = os.environ.get("CKPT_UPLOAD_TMP", "").strip()
    bases = [
        ("/tmp", ("ckpt_upload_", "ckpt_zip_", "emergency_checkpoint_")),
        (remote_base, ("ckpt_zip_", "ckpt_upload_", "emergency_checkpoint_")),
        (ckpt_dir, (".ckpt_snap_", "ckpt_upload_", "emergency_checkpoint_")),
    ]
    if tmp_env:
        bases.append((tmp_env, ("ckpt_upload_", "ckpt_zip_", "emergency_checkpoint_")))
    for base, prefixes in bases:
        if not base or not os.path.isdir(base):
            continue
        for name in os.listdir(base):
            if any(name.startswith(p) for p in prefixes):
                p = os.path.join(base, name)
                try:
                    if os.path.isdir(p):
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        os.remove(p)
                except Exception:
                    pass


def read_train_state(ckpt_dir, stage="pretrain"):
    state_file = STAGE_STATE_FILES.get(stage, "train_state.txt")
    state_path = os.path.join(ckpt_dir, state_file)
    info = {}
    if os.path.isfile(state_path):
        try:
            with open(state_path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if "=" in line:
                        k, v = line.split("=", 1)
                        info[k.strip()] = v.strip()
        except Exception:
            pass
    return info


def promote_final_checkpoints(ckpt_dir, guard_log, train_log, stage="pretrain"):
    """Atomically promote pretrain final weights+optim ONLY as a complete pair."""
    if stage != "pretrain":
        return
    w_final = os.path.join(ckpt_dir, "ckpt_pretrain_final.safetensors")
    o_final = os.path.join(ckpt_dir, "ckpt_optim_final.safetensors")
    if not (os.path.isfile(w_final) and os.path.isfile(o_final)):
        if os.path.isfile(w_final) or os.path.isfile(o_final):
            log_msg(
                "Skipping partial *_final promotion (both weights and optim must exist) to prevent mismatch.",
                guard_log, train_log, also_train=True,
            )
        return
    w_sz = os.path.getsize(w_final)
    o_sz = os.path.getsize(o_final)
    min_bytes = 100 * 1024 * 1024
    if w_sz <= min_bytes or o_sz <= min_bytes:
        log_msg(
            f"Skipping suspiciously small final pair (weights={w_sz}B, optim={o_sz}B); keeping existing active checkpoint.",
            guard_log, train_log, also_train=True,
        )
        for p in (w_final, o_final):
            try:
                os.remove(p)
            except OSError:
                pass
        return

    os.replace(w_final, os.path.join(ckpt_dir, "ckpt_pretrain.safetensors"))
    os.replace(o_final, os.path.join(ckpt_dir, "ckpt_optim.safetensors"))
    log_msg(
        f"Promoted final pair -> ckpt_pretrain.safetensors ({w_sz/(1024*1024):.1f} MiB) & "
        f"ckpt_optim.safetensors ({o_sz/(1024*1024):.1f} MiB)",
        guard_log, train_log, also_train=True,
    )


def _resolve_stage_files(ckpt_dir, stage="pretrain"):
    state_file = STAGE_STATE_FILES.get(stage, "train_state.txt")
    optim_file = STAGE_OPTIM_FILES.get(stage, "ckpt_optim.safetensors")
    if stage == "pretrain":
        weights_file = "ckpt_pretrain.safetensors"
    else:
        state = read_train_state(ckpt_dir, stage=stage)
        weights_file = state.get("last_ckpt", "")
        if not weights_file or not os.path.isfile(os.path.join(ckpt_dir, weights_file)):
            cands = glob.glob(os.path.join(ckpt_dir, f"ckpt_{stage}_*.safetensors"))
            cands = [c for c in cands if os.path.basename(c) != optim_file]
            weights_file = os.path.basename(max(cands, key=os.path.getmtime)) if cands else f"ckpt_{stage}_final.safetensors"
    return [weights_file, optim_file, state_file]


def fast_zip_and_upload(proj_dir, ckpt_dir, folder_id, guard_log, train_log,
                        stage="pretrain", remote_base="/workspace"):
    scripts_dir = os.path.join(proj_dir, "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import upload_gdrive as ug

    req_names = _resolve_stage_files(ckpt_dir, stage=stage)
    files_to_pack = []
    for fname in req_names:
        fpath = os.path.join(ckpt_dir, fname)
        if os.path.isfile(fpath) and os.path.getsize(fpath) > 0:
            files_to_pack.append((fname, fpath))

    if len(files_to_pack) != 3:
        log_msg(
            f"ERROR: Incomplete {stage} checkpoint (found {[n for n, _ in files_to_pack]}, need {req_names}) — aborting upload to protect Drive!",
            guard_log, train_log, also_train=True,
        )
        return False

    state = read_train_state(ckpt_dir, stage=stage)
    step = state.get("step", "unknown")
    tokens = state.get("tokens_processed", "unknown")

    zip_root = os.environ.get("CKPT_UPLOAD_TMP", "").strip() or remote_base or ckpt_dir
    os.makedirs(zip_root, exist_ok=True)
    remote_zip_name = "checkpoint_latest.zip" if stage == "pretrain" else f"checkpoint_{stage}.zip"
    zip_path = os.path.join(zip_root, f"emergency_{remote_zip_name}")

    prev_cwd = os.getcwd()
    try:
        if os.path.isdir(proj_dir):
            os.chdir(proj_dir)
        if os.path.exists(zip_path):
            os.remove(zip_path)

        t0 = time.time()
        log_msg(
            f"Packing {len(files_to_pack)} files (ZIP_STORED fast mode) for stage={stage} step={step} tokens={tokens}...",
            guard_log, train_log, also_train=True,
        )
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for fname, fpath in files_to_pack:
                zf.write(fpath, arcname=fname)
        zip_size = os.path.getsize(zip_path)
        zip_mb = zip_size / (1024 * 1024)
        log_msg(
            f"Packed {zip_mb:.1f} MiB in {time.time() - t0:.1f}s -> uploading {remote_zip_name} to Drive...",
            guard_log, train_log, also_train=True,
        )

        from googleapiclient.discovery import build

        target_folder = folder_id or os.environ.get("GDRIVE_FOLDER_ID", "") or ug.GDRIVE_FOLDER_ID
        if not target_folder:
            log_msg("ERROR: No Google Drive folder ID configured!", guard_log, train_log, also_train=True)
            return False

        for attempt in range(1, 3):
            try:
                creds = ug.get_credentials()
                if creds is None:
                    log_msg("ERROR: Google Drive credentials unavailable!", guard_log, train_log, also_train=True)
                    return False
                service = build("drive", "v3", credentials=creds, cache_discovery=False)
                t_up = time.time()
                file_id, _ = ug.upload_file_to_drive(service, zip_path, target_folder, filename=remote_zip_name)
                metadata = (service.files().get(fileId=file_id, fields="size", supportsAllDrives=True).execute()
                            if file_id and file_id != "?" else {})
                if metadata.get("size") == str(zip_size):
                    log_msg(
                        f"EMERGENCY UPLOAD COMPLETE in {time.time() - t_up:.1f}s! stage={stage} step={step} tokens={tokens} ({zip_mb:.1f} MiB)",
                        guard_log, train_log, also_train=True,
                    )
                    return True
                log_msg(f"Upload attempt {attempt}: Drive did not confirm the expected archive size.", guard_log, train_log)
            except Exception as e:
                log_msg(f"Upload attempt {attempt} failed: {e}", guard_log, train_log, also_train=True)
                time.sleep(3)

        log_msg("ERROR: All emergency upload attempts failed!", guard_log, train_log, also_train=True)
        return False
    finally:
        try:
            os.chdir(prev_cwd)
        except OSError:
            pass
        if os.path.isfile(zip_path):
            try:
                os.remove(zip_path)
            except OSError:
                pass


def trigger_emergency_save(args, credit):
    stage = getattr(args, "stage", "pretrain") or "pretrain"
    save_deadline = getattr(args, "save_deadline", 240)
    log_msg(
        f"LOW BALANCE TRIGGERED: credit=${credit:.4f} <= threshold=${args.threshold:.4f}! Executing emergency checkpoint save & upload (stage={stage})...",
        args.guard_log, args.train_log, also_train=True,
    )

    # 1. Always write both .train_stop and .train_emergency_stop so trainer skips its own upload
    os.makedirs(args.remote_base, exist_ok=True)
    emerg_flag = os.path.join(args.remote_base, EMERGENCY_STOP_FILE)
    stop_flag = os.path.join(args.remote_base, ".train_stop")
    os.environ.setdefault("TW_TRAIN_STOP_FILE", emerg_flag)
    with open(emerg_flag, "w", encoding="utf-8") as f:
        f.write(f"low_balance credit={credit:.4f}\n")
    with open(stop_flag, "w", encoding="utf-8") as f:
        f.write(f"low_balance credit={credit:.4f}\n")

    # 2. Immediately cut any in-progress Google Drive upload
    if pgrep(UPLOAD_PROCESS):
        log_msg("Cutting in-progress upload_gdrive.py...", args.guard_log, args.train_log, also_train=True)
    kill_uploads(args.remote_base, args.ckpt_dir)

    # 3. Stop supervisor tmux session (only if tmux is installed)
    safe_tmux_kill(getattr(args, "watch_tmux", "watch_train"))

    # 4. Gracefully interrupt training so it flushes the exact latest step
    train_pat = r"build/train_(pretrain|sft)_cuda"
    requested_at = time.time_ns()
    trainer_was_running = pgrep(train_pat)
    if trainer_was_running:
        log_msg("Sending SIGINT to trainer to flush latest step checkpoint...", args.guard_log, args.train_log, also_train=True)
        run_cmd(["pkill", "-INT", "-f", train_pat])

        deadline = time.monotonic() + max(30, int(save_deadline))
        while time.monotonic() < deadline:
            if not pgrep(train_pat):
                break
            time.sleep(1)

        if pgrep(train_pat):
            log_msg("Force-stopping remaining trainer process (SIGTERM/SIGKILL)...", args.guard_log, args.train_log, also_train=True)
            run_cmd(["pkill", "-TERM", "-f", train_pat])
            time.sleep(3)
            if pgrep(train_pat):
                run_cmd(["pkill", "-9", "-f", train_pat])

    # 5. Kill training tmux session & any leftover upload processes
    safe_tmux_kill(getattr(args, "train_tmux", "train"))
    kill_uploads(args.remote_base, args.ckpt_dir)
    time.sleep(1)

    if args.destroy_after_upload:
        if stage == "pretrain":
            required = ("ckpt_pretrain_final.safetensors", "ckpt_optim_final.safetensors", "train_state.txt")
        else:
            required = tuple(_resolve_stage_files(args.ckpt_dir, stage=stage))
        try:
            files = [os.stat(os.path.join(args.ckpt_dir, name)) for name in required]
            # Allow 2s coarse kernel filesystem timestamp skew when trainer flushed on SIGINT
            fresh = (not trainer_was_running) or all(f.st_mtime_ns >= (requested_at - 2_000_000_000) for f in files)
            complete = all(f.st_size > 100 * 1024 * 1024 for f in files[:2])
            state = read_train_state(args.ckpt_dir, stage=stage)
            valid_state = state.get("step", "").isdigit() and (
                stage != "pretrain" or state.get("tokens_processed", "").isdigit()
            )
        except OSError:
            fresh = complete = valid_state = False
        if not (fresh and complete and valid_state) or pgrep(train_pat) or pgrep(UPLOAD_PROCESS):
            log_msg("ERROR: Latest final checkpoint not confirmed — no upload or destroy; manual recovery required.",
                    args.guard_log, args.train_log, also_train=True)
            return

    # 6. Promote *_final.safetensors -> active checkpoint filenames (atomic pair for pretrain)
    promote_final_checkpoints(args.ckpt_dir, args.guard_log, args.train_log, stage=stage)

    # 7. Fast zip + upload to Google Drive
    uploaded = fast_zip_and_upload(
        args.proj_dir, args.ckpt_dir, args.folder_id, args.guard_log, args.train_log,
        stage=stage, remote_base=args.remote_base,
    )
    if args.destroy_after_upload:
        if not uploaded:
            log_msg("ERROR: Upload unconfirmed — keeping instance and local checkpoint; manual recovery required.",
                    args.guard_log, args.train_log, also_train=True)
            return
        log_msg(f"Emergency backup confirmed; destroying Vast instance {args.instance_id}.",
                args.guard_log, args.train_log, also_train=True)
        destroy_instance(args.instance_api_key, args.instance_id)
        log_msg("Vast destroy confirmed.", args.guard_log, args.train_log, also_train=True)


def _read_api_key(args):
    if getattr(args, "api_key_file", ""):
        try:
            with open(args.api_key_file, "r", encoding="utf-8") as f:
                key = f.read().strip()
            if key:
                return key
        except OSError as e:
            print(f"[BALANCE-GUARD] ERROR: cannot read --api-key-file {args.api_key_file}: {e}", file=sys.stderr)
            sys.exit(1)
    return (args.api_key or "").strip()


def main():
    p = argparse.ArgumentParser(description="Vast.ai low-balance emergency checkpoint guard (Tier A 1.37B)")
    p.add_argument("--api_key", default=os.environ.get("VAST_API_KEY", ""),
                   help="Vast API key (prefer VAST_API_KEY env or --api-key-file to keep out of ps)")
    p.add_argument("--api-key-file", default=os.environ.get("VAST_API_KEY_FILE", ""),
                   help="Path to 0600 file containing the Vast API key")
    p.add_argument("--threshold", type=float, default=_env_float("LOW_BALANCE_THRESHOLD", 0.50),
                   help="USD credit threshold to trigger emergency save [default: 0.50]")
    p.add_argument("--poll_sec", type=int, default=_env_int("LOW_BALANCE_POLL_SEC", 20))
    p.add_argument("--max-poll-errors", type=int, default=_env_int("LOW_BALANCE_MAX_ERRORS", 15),
                   help="Consecutive API poll failures before exiting with alert (0 = unlimited)")
    p.add_argument("--save-deadline", type=int, default=_env_int("LOW_BALANCE_SAVE_DEADLINE", 240),
                   help="Seconds to wait for trainer SIGINT checkpoint flush [default: 240]")
    p.add_argument("--stage", default=os.environ.get("TRAIN_STAGE", "pretrain"),
                   choices=["pretrain", "sft", "dpo", "phone", "rl"])
    p.add_argument("--remote_base", default=os.environ.get("REMOTE_BASE", "/workspace"))
    p.add_argument("--proj_dir", default=os.environ.get("PROJ_DIR", "/workspace/transformer_1b_cuda"))
    p.add_argument("--ckpt_dir", default=os.environ.get("CKPT_DIR", "/workspace/checkpoints"))
    p.add_argument("--folder_id", default=os.environ.get("GDRIVE_FOLDER_ID", ""))
    p.add_argument("--train_log", default=os.environ.get("TRAIN_LOG", "/workspace/speed_monitoring_gpu/train.log"))
    p.add_argument("--guard_log", default=os.environ.get("GUARD_LOG", "/workspace/speed_monitoring_gpu/balance_guard.log"))
    p.add_argument("--once", action="store_true", help="Check balance once and exit (dry check)")
    p.add_argument("--check-start", action="store_true", help="Fail preflight if credit is at or below the reserve")
    p.add_argument("--destroy-after-upload", action="store_true")
    p.add_argument("--instance-id", default=os.environ.get("VAST_INSTANCE_ID", ""))
    args = p.parse_args()
    if not math.isfinite(args.threshold) or args.threshold <= 0 or args.poll_sec <= 0:
        p.error("Balance threshold and poll period must be positive")
    if args.destroy_after_upload:
        runtime_id = os.environ.get("CONTAINER_ID", "")
        args.instance_api_key = os.environ.get("CONTAINER_API_KEY", "")
        if not (args.instance_id.isascii() and args.instance_id.isdecimal() and int(args.instance_id) > 0):
            p.error("--destroy-after-upload requires a positive Vast instance ID")
        if runtime_id != args.instance_id:
            p.error("Configured Vast instance ID does not match CONTAINER_ID")
        if not args.instance_api_key:
            p.error("--destroy-after-upload requires Vast's instance-scoped CONTAINER_API_KEY")

    api_key = _read_api_key(args)
    if not api_key:
        print("[BALANCE-GUARD] ERROR: VAST_API_KEY is empty; exiting.", file=sys.stderr)
        sys.exit(1)

    log_msg(
        f"Started | stage={args.stage} | threshold=${args.threshold:.4f} | poll={args.poll_sec}s | ckpt_dir={args.ckpt_dir}",
        args.guard_log,
    )

    last_hb = 0.0
    consec_err = 0
    while True:
        try:
            credit = fetch_credit(api_key)
            consec_err = 0
            now = time.time()
            if args.once or args.check_start or now - last_hb >= 900:
                log_msg(f"Heartbeat OK | credit=${credit:.4f} (threshold=${args.threshold:.4f})", args.guard_log)
                last_hb = now
            if args.check_start:
                sys.exit(0 if credit > args.threshold else 1)
            if args.once:
                return
        except urllib.error.HTTPError as e:
            consec_err += 1
            log_msg(f"API HTTP error {e.code} (#{consec_err}): {e}", args.guard_log, args.train_log, also_train=(consec_err == 1))
            if args.once or args.check_start or e.code in (401, 403):
                log_msg("FATAL: Auth error (401/403) polling Vast API — exiting guard!", args.guard_log, args.train_log, also_train=True)
                sys.exit(1)
            if args.max_poll_errors > 0 and consec_err >= args.max_poll_errors:
                log_msg(f"FATAL: {consec_err} consecutive API poll errors — exiting guard!", args.guard_log, args.train_log, also_train=True)
                sys.exit(1)
        except Exception as e:
            consec_err += 1
            if consec_err in (1, 5, 10) or consec_err % 20 == 0:
                log_msg(f"API poll error (#{consec_err}): {e}", args.guard_log)
            if args.once or args.check_start:
                sys.exit(1)
            if args.max_poll_errors > 0 and consec_err >= args.max_poll_errors:
                log_msg(f"FATAL: {consec_err} consecutive API poll errors — exiting guard!", args.guard_log, args.train_log, also_train=True)
                sys.exit(1)
        else:
            if credit <= args.threshold:
                try:
                    trigger_emergency_save(args, credit)
                except Exception as e:
                    log_msg(f"Emergency shutdown failed: {e}; manual recovery required.",
                            args.guard_log, args.train_log, also_train=True)
                    sys.exit(1)
                return
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
