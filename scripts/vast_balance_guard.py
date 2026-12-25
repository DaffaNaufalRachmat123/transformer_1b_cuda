#!/usr/bin/env python3
"""
Low-balance emergency checkpoint guard for Vast.ai training instances.

Polls the Vast.ai user credit API every POLL_SEC seconds. When credit drops
to or below THRESHOLD (default: $0.03):
  1. Creates /workspace/.train_stop so run_train.sh does not auto-restart.
  2. Immediately cuts any in-progress upload_gdrive.py & cleans temp upload dirs.
  3. Sends SIGINT to train_pretrain_cuda / train_sft_cuda so it flushes the
     exact latest step checkpoint to disk, then cuts any auto-spawned upload
     and terminates the training tmux session.
  4. Atomically promotes *_final.safetensors -> ckpt_pretrain.safetensors &
     ckpt_optim.safetensors (preserving the exact latest step cleanly).
   5. Packs checkpoint_latest.zip with ZIP_STORED and uploads to Google Drive.
   6. Optionally destroys the configured instance, only after upload succeeds.
"""
import argparse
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
UPLOAD_PROCESS = r"python[0-9.]* +([^ ]*/)?upload_gdrive\.py( |$)"
EMERGENCY_STOP_FILE = ".train_emergency_stop"


def now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())


def log_msg(msg, guard_log, train_log=None, also_train=False):
    line = f"[BALANCE-GUARD] {now_str()} | {msg}"
    print(line, flush=True)
    for path, enabled in ((guard_log, True), (train_log, also_train)):
        if enabled and path:
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass


def fetch_credit(api_key, timeout=15):
    req = urllib.request.Request(
        VAST_USER_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "vast-balance-guard/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    data = data.get("user") or data
    if "credit" not in data or data["credit"] is None:
        raise ValueError(f"Missing 'credit' in Vast API response: {list(data.keys())}")
    return float(data["credit"])


def destroy_instance(api_key, instance_id):
    if not (instance_id.isascii() and instance_id.isdecimal() and int(instance_id) > 0):
        raise ValueError("Expected a positive Vast instance ID")
    req = urllib.request.Request(
        f"{VAST_INSTANCES_URL}{instance_id}/", method="DELETE",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                if json.load(resp).get("success") is True:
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


def pgrep(pattern):
    r = run_cmd(["pgrep", "-f", pattern])
    return r.returncode == 0 and bool(r.stdout.strip())


def kill_uploads(remote_base, ckpt_dir):
    run_cmd(["pkill", "-9", "-f", UPLOAD_PROCESS])
    # Clean any stale temp zip/snapshot directories so disk is free
    for base, prefixes in (
        ("/tmp", ("ckpt_upload_", "ckpt_zip_", "emergency_checkpoint_")),
        (remote_base, ("ckpt_zip_", "ckpt_upload_")),
        (ckpt_dir, (".ckpt_snap_",)),
    ):
        if not os.path.isdir(base):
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


def read_train_state(ckpt_dir):
    state_path = os.path.join(ckpt_dir, "train_state.txt")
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


def promote_final_checkpoints(ckpt_dir, guard_log, train_log):
    for stem in ("ckpt_pretrain", "ckpt_optim"):
        final_p = os.path.join(ckpt_dir, f"{stem}_final.safetensors")
        active_p = os.path.join(ckpt_dir, f"{stem}.safetensors")
        if os.path.isfile(final_p):
            sz = os.path.getsize(final_p)
            if sz > 100 * 1024 * 1024:  # sanity check: >100 MB
                os.replace(final_p, active_p)
                log_msg(
                    f"Promoted {stem}_final.safetensors -> {stem}.safetensors ({sz / (1024*1024):.1f} MiB)",
                    guard_log,
                    train_log,
                    also_train=True,
                )
            else:
                log_msg(
                    f"Skipping suspiciously small {final_p} ({sz} bytes); keeping existing {stem}.safetensors",
                    guard_log,
                    train_log,
                    also_train=True,
                )
                try:
                    os.remove(final_p)
                except Exception:
                    pass


def fast_zip_and_upload(proj_dir, ckpt_dir, folder_id, guard_log, train_log):
    sys.path.insert(0, os.path.join(proj_dir, "scripts"))
    import upload_gdrive as ug

    # Ensure cwd is project dir so upload_gdrive finds gdrive_token.json
    os.chdir(proj_dir)

    files_to_pack = []
    for fname in ("ckpt_pretrain.safetensors", "ckpt_optim.safetensors", "train_state.txt"):
        fpath = os.path.join(ckpt_dir, fname)
        if os.path.isfile(fpath):
            files_to_pack.append((fname, fpath))

    if len(files_to_pack) != 3:
        log_msg("ERROR: Incomplete checkpoint — aborting upload to protect Drive!", guard_log, train_log, also_train=True)
        return False

    state = read_train_state(ckpt_dir)
    step = state.get("step", "unknown")
    tokens = state.get("tokens_processed", "unknown")

    zip_path = "/tmp/emergency_checkpoint_latest.zip"
    if os.path.exists(zip_path):
        os.remove(zip_path)

    t0 = time.time()
    log_msg(
        f"Packing {len(files_to_pack)} files (ZIP_STORED fast mode) for step={step} tokens={tokens}...",
        guard_log,
        train_log,
        also_train=True,
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for fname, fpath in files_to_pack:
            zf.write(fpath, arcname=fname)
    zip_size = os.path.getsize(zip_path)
    zip_mb = zip_size / (1024 * 1024)
    log_msg(f"Packed {zip_mb:.1f} MiB in {time.time() - t0:.1f}s -> uploading to Drive...", guard_log, train_log, also_train=True)

    from googleapiclient.discovery import build

    target_folder = folder_id or ug.GDRIVE_FOLDER_ID
    for attempt in range(1, 3):
        try:
            creds = ug.get_credentials()
            if creds is None:
                log_msg("ERROR: Google Drive credentials unavailable!", guard_log, train_log, also_train=True)
                return False
            service = build("drive", "v3", credentials=creds)
            t_up = time.time()
            file_id, _ = ug.upload_file_to_drive(service, zip_path, target_folder, filename="checkpoint_latest.zip")
            metadata = (service.files().get(fileId=file_id, fields="size", supportsAllDrives=True).execute()
                        if file_id and file_id != "?" else {})
            if metadata.get("size") == str(zip_size):
                log_msg(
                    f"EMERGENCY UPLOAD COMPLETE in {time.time() - t_up:.1f}s! step={step} tokens={tokens} ({zip_mb:.1f} MiB)",
                    guard_log,
                    train_log,
                    also_train=True,
                )
                try:
                    os.remove(zip_path)
                except Exception:
                    pass
                return True
            log_msg(f"Upload attempt {attempt}: Drive did not confirm the expected archive size.", guard_log, train_log)
        except Exception as e:
            log_msg(f"Upload attempt {attempt} failed: {e}", guard_log, train_log, also_train=True)
            time.sleep(3)

    log_msg("ERROR: All emergency upload attempts failed!", guard_log, train_log, also_train=True)
    return False


def trigger_emergency_save(args, credit):
    log_msg(
        f"LOW BALANCE TRIGGERED: credit=${credit:.4f} <= threshold=${args.threshold:.4f}! Executing emergency checkpoint save & upload...",
        args.guard_log,
        args.train_log,
        also_train=True,
    )

    # 1. Prevent run_train.sh supervisor from auto-restarting
    stop_flag = os.path.join(args.remote_base, ".train_stop")
    if args.destroy_after_upload:
        with open(os.path.join(args.remote_base, EMERGENCY_STOP_FILE), "w"):
            pass
    with open(stop_flag, "w") as f:
        f.write(f"low_balance credit={credit:.4f}\n")

    # 2. Immediately cut any in-progress Google Drive upload
    if pgrep(UPLOAD_PROCESS):
        log_msg("Cutting in-progress upload_gdrive.py...", args.guard_log, args.train_log, also_train=True)
    kill_uploads(args.remote_base, args.ckpt_dir)

    # 3. Stop watch9b so it cannot restart training mid-shutdown
    run_cmd(["tmux", "kill-session", "-t", "watch9b"])

    # 4. Gracefully interrupt training so it flushes the exact latest step
    train_pat = r"build/train_(pretrain|sft)_cuda"
    requested_at = time.time_ns()
    if pgrep(train_pat):
        log_msg("Sending SIGINT to trainer to flush latest step checkpoint...", args.guard_log, args.train_log, also_train=True)
        run_cmd(["pkill", "-INT", "-f", train_pat])

        # Let an in-flight step/save finish. The pretrain trainer skips its
        # own final upload when the guard's stop file is present.
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if not pgrep(train_pat):
                break
            if not args.destroy_after_upload and pgrep(UPLOAD_PROCESS):
                kill_uploads(args.remote_base, args.ckpt_dir)
                break
            time.sleep(1)

        if pgrep(train_pat):
            log_msg("Force-stopping remaining trainer process (SIGTERM/SIGKILL)...", args.guard_log, args.train_log, also_train=True)
            run_cmd(["pkill", "-TERM", "-f", train_pat])
            time.sleep(3)
            if pgrep(train_pat):
                run_cmd(["pkill", "-9", "-f", train_pat])

    # 5. Kill training tmux session & any leftover upload processes
    run_cmd(["tmux", "kill-session", "-t", "train"])
    kill_uploads(args.remote_base, args.ckpt_dir)
    time.sleep(1)

    if args.destroy_after_upload:
        required = ("ckpt_pretrain_final.safetensors", "ckpt_optim_final.safetensors", "train_state.txt")
        try:
            files = [os.stat(os.path.join(args.ckpt_dir, name)) for name in required]
            fresh = all(f.st_mtime_ns >= requested_at for f in files)
            complete = all(f.st_size > 100 * 1024 * 1024 for f in files[:2])
            state = read_train_state(args.ckpt_dir)
            valid_state = all(state.get(k, "").isdigit() for k in ("step", "tokens_processed"))
        except OSError:
            fresh = complete = valid_state = False
        if not (fresh and complete and valid_state) or pgrep(train_pat) or pgrep(UPLOAD_PROCESS):
            log_msg("ERROR: Latest final checkpoint not confirmed — no upload or destroy; manual recovery required.",
                    args.guard_log, args.train_log, also_train=True)
            return

    # 6. Promote *_final.safetensors -> active checkpoint filenames
    promote_final_checkpoints(args.ckpt_dir, args.guard_log, args.train_log)

    # 7. Fast zip + upload to Google Drive
    uploaded = fast_zip_and_upload(args.proj_dir, args.ckpt_dir, args.folder_id, args.guard_log, args.train_log)
    if args.destroy_after_upload:
        if not uploaded:
            log_msg("ERROR: Upload unconfirmed — keeping instance and local checkpoint; manual recovery required.",
                    args.guard_log, args.train_log, also_train=True)
            return
        log_msg(f"Emergency backup confirmed; destroying Vast instance {args.instance_id}.",
                args.guard_log, args.train_log, also_train=True)
        destroy_instance(args.instance_api_key, args.instance_id)
        log_msg("Vast destroy confirmed.", args.guard_log, args.train_log, also_train=True)


def main():
    p = argparse.ArgumentParser(description="Vast.ai low-balance emergency checkpoint guard")
    p.add_argument("--api_key", default=os.environ.get("VAST_API_KEY", ""))
    p.add_argument("--threshold", type=float, default=float(os.environ.get("LOW_BALANCE_THRESHOLD", "0.03")))
    p.add_argument("--poll_sec", type=int, default=int(os.environ.get("LOW_BALANCE_POLL_SEC", "20")))
    p.add_argument("--remote_base", default=os.environ.get("REMOTE_BASE", "/workspace"))
    p.add_argument("--proj_dir", default=os.environ.get("PROJ_DIR", "/workspace/transformer_500m_cuda"))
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

    if not args.api_key:
        print("[BALANCE-GUARD] ERROR: VAST_API_KEY is empty; exiting.", file=sys.stderr)
        sys.exit(1)

    log_msg(
        f"Started | threshold=${args.threshold:.4f} | poll={args.poll_sec}s | ckpt_dir={args.ckpt_dir}",
        args.guard_log,
    )

    last_hb = 0.0
    consec_err = 0
    while True:
        try:
            credit = fetch_credit(args.api_key)
            consec_err = 0
            now = time.time()
            if args.once or args.check_start or now - last_hb >= 900:  # heartbeat every 15 min
                log_msg(f"Heartbeat OK | credit=${credit:.4f} (threshold=${args.threshold:.4f})", args.guard_log)
                last_hb = now
            if args.check_start:
                sys.exit(0 if credit > args.threshold else 1)
            if args.once:
                return
        except Exception as e:
            consec_err += 1
            if consec_err in (1, 5, 20) or consec_err % 60 == 0:
                log_msg(f"API poll error (#{consec_err}): {e}", args.guard_log)
            if args.once or args.check_start:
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
