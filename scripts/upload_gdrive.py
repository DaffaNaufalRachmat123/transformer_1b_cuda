#!/usr/bin/env python3
"""
Upload checkpoint files to Google Drive via OAuth2.
Works on Vast.ai, Kaggle (no mount needed), and Colab.

Usage (called automatically by train_pretrain_cuda / train_sft_cuda):
  GDRIVE_FOLDER_ID=<folder_id> python3 scripts/upload_gdrive.py \
      --ckpt_dir /workspace/checkpoints --step 5000 --tokens 192000000 --zip

Setup (one-time, run locally):
  1. Go to https://console.cloud.google.com/ -> your GCP project
  2. APIs & Services -> Credentials -> Create OAuth Client ID -> Desktop App
  3. Download the client_secret_*.json file into the repo root
  4. Run: python3 scripts/upload_gdrive.py --auth (follow browser prompt)
  5. Export GDRIVE_FOLDER_ID=<your_drive_folder_id> (or pass --folder_id)
"""
import argparse, glob, json, os, sys, time, zipfile, shutil, tempfile

# ─── CONFIG (env-driven; override via GDRIVE_FOLDER_ID or --folder_id) ───────
GDRIVE_FOLDER_ID = os.environ.get('GDRIVE_FOLDER_ID', '')
TOKEN_FILENAME   = 'gdrive_token.json'
SCOPES = ['https://www.googleapis.com/auth/drive.file']
# ──────────────────────────────────────────────────────────────────────────────

def find_token_file():
    """Find OAuth2 token file in common locations (GDRIVE_TOKEN env checked first)."""
    candidates = []
    env_tok = os.environ.get('GDRIVE_TOKEN', '').strip()
    if env_tok:
        candidates.append(env_tok)
    env_cache = os.environ.get('GDRIVE_TOKEN_CACHE', '').strip()
    if env_cache:
        candidates.append(env_cache)
    candidates.extend([
        TOKEN_FILENAME,
        os.path.join('/kaggle/working/transformer_1b_cuda', TOKEN_FILENAME),
        os.path.join('/kaggle/working/transformer_500m_cuda', TOKEN_FILENAME),
        os.path.join('/kaggle/working', TOKEN_FILENAME),
        os.path.join(os.path.dirname(__file__), '..', TOKEN_FILENAME),
    ])
    # Also search kaggle input datasets (read-only)
    kaggle_input = '/kaggle/input'
    if os.path.isdir(kaggle_input):
        for ds in sorted(os.listdir(kaggle_input)):
            candidates.append(os.path.join(kaggle_input, ds, TOKEN_FILENAME))
            candidates.append(os.path.join(kaggle_input, ds, 'transformer_1b_cuda', TOKEN_FILENAME))
            candidates.append(os.path.join(kaggle_input, ds, 'transformer_500m_cuda', TOKEN_FILENAME))
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return None

def _write_token_safely(token_path, token_json):
    """Write refreshed OAuth token, falling back to a writable location on EROFS."""
    targets = [token_path]
    env_cache = os.environ.get('GDRIVE_TOKEN_CACHE', '').strip()
    if env_cache:
        targets.append(env_cache)
    if os.path.isdir('/kaggle/working'):
        targets.append(os.path.join('/kaggle/working', TOKEN_FILENAME))
    targets.append(os.path.join(tempfile.gettempdir(), TOKEN_FILENAME))

    for dst in targets:
        try:
            parent = os.path.dirname(os.path.abspath(dst))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(dst, 'w', encoding='utf-8') as f:
                f.write(token_json)
            try:
                os.chmod(dst, 0o600)
            except OSError:
                pass
            if dst != token_path:
                print(f"[UPLOAD] Token source read-only; cached refreshed token to {dst}", file=sys.stderr)
            return True
        except OSError:
            continue
    print("[UPLOAD] WARN: could not persist refreshed token to disk (continuing in-memory)", file=sys.stderr)
    return False

def get_credentials():
    """Get OAuth2 credentials from saved token file (refresh token flow)."""
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request

    token_path = find_token_file()
    if token_path is None:
        print(f"[UPLOAD] Token file '{TOKEN_FILENAME}' not found!", file=sys.stderr)
        print(f"[UPLOAD] Run: python3 scripts/upload_gdrive.py --auth", file=sys.stderr)
        return None

    creds = Credentials.from_authorized_user_file(token_path, SCOPES)
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        _write_token_safely(token_path, creds.to_json())
    return creds

def do_auth_flow():
    """Interactive OAuth2 flow — run this ONCE locally to generate token file."""
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError:
        print("Install: pip install google-auth-oauthlib")
        sys.exit(1)

    client_secret = None
    for name in sorted(os.listdir('.')):
        if name.startswith('client_secret') and name.endswith('.json'):
            client_secret = name
            break
    if not client_secret:
        print("ERROR: Download OAuth Desktop client JSON from Google Cloud Console")
        print("       (APIs & Services -> Credentials -> OAuth 2.0 Client IDs -> Download)")
        print("       Place it in this directory as client_secret_*.json")
        sys.exit(1)

    flow = InstalledAppFlow.from_client_secrets_file(client_secret, SCOPES)
    creds = flow.run_local_server(port=0, prompt="select_account")

    token_path = TOKEN_FILENAME
    _write_token_safely(token_path, creds.to_json())
    print(f"[AUTH] Token saved to {token_path}")
    return creds

def _escape_drive_q(s):
    return str(s).replace("\\", "\\\\").replace("'", "\\'")

def upload_file_to_drive(service, filepath, folder_id, filename=None):
    """Upload or update a single file in a Google Drive folder with progress."""
    from googleapiclient.http import MediaFileUpload
    from googleapiclient.errors import HttpError

    fname = filename or os.path.basename(filepath)
    file_size = os.path.getsize(filepath)
    size_mb = file_size / 1e6

    chunk_size = 25 * 1024 * 1024
    media = MediaFileUpload(filepath, resumable=True, chunksize=chunk_size)

    try:
        q = (f"name='{_escape_drive_q(fname)}' and "
             f"'{_escape_drive_q(folder_id)}' in parents and trashed=false")
        results = service.files().list(
            q=q,
            orderBy="modifiedTime desc",
            fields="files(id,name)", spaces='drive',
            supportsAllDrives=True, includeItemsFromAllDrives=True
        ).execute()
    except HttpError as e:
        if e.resp.status == 404:
            print(f"[UPLOAD] ERROR: Folder ID '{folder_id}' not accessible!", file=sys.stderr)
            raise
        raise

    existing = results.get('files', [])

    if existing:
        file_id = existing[0]['id']
        request = service.files().update(fileId=file_id, media_body=media,
                                         supportsAllDrives=True)
        action = 'updated'
    else:
        meta = {'name': fname, 'parents': [folder_id]}
        request = service.files().create(body=meta, media_body=media, fields='id',
                                         supportsAllDrives=True)
        action = 'created'

    t0 = time.time()
    print(f"[UPLOAD] {fname} ({size_mb:.1f} MB) uploading...", flush=True)
    response = None
    while response is None:
        status, response = request.next_chunk(num_retries=5)
        if status:
            pct = int(status.progress() * 100)
            uploaded_mb = status.resumable_progress / 1e6
            elapsed = time.time() - t0
            speed_mbs = uploaded_mb / elapsed if elapsed > 0 else 0
            eta_s = (size_mb - uploaded_mb) / speed_mbs if speed_mbs > 0 else 0
            bar_filled = min(20, pct // 5)
            bar = '=' * bar_filled + '>' + '.' * max(0, 20 - bar_filled - 1)
            print(f"\r[UPLOAD] {fname} [{bar}] {pct}% | {uploaded_mb:.0f}/{size_mb:.0f} MB | {speed_mbs:.1f} MB/s | ETA {int(eta_s)}s", end='', flush=True)

    total_time = time.time() - t0
    avg_speed = size_mb / total_time if total_time > 0 else 0
    file_id = response.get('id', existing[0]['id'] if existing else '?')
    print(f"\r[UPLOAD] {fname} [====================] 100% | {size_mb:.0f} MB | {avg_speed:.1f} MB/s | {action} in {total_time:.0f}s ✓{'':20}")
    return file_id, action

def upload(ckpt_dir, step, tokens, folder_id=None, use_zip=False, prepare_only=False, stage="pretrain"):
    # ─── File list per stage ─────────────────────────────────────────────────
    _STAGE_STATE_FILE = {
        "pretrain": "train_state.txt",
        "sft":      "train_state_sft.txt",
        "dpo":      "train_state_dpo.txt",
        "phone":    "train_state_phone.txt",
        "rl":       "train_state_rl.txt",
    }
    _STAGE_OPTIM_FILE = {
        "pretrain": "ckpt_optim.safetensors",
        "sft":      "ckpt_sft_optim.safetensors",
        "dpo":      "ckpt_dpo_optim.safetensors",
        "phone":    "ckpt_phone_optim.safetensors",
        "rl":       "ckpt_rl_optim.safetensors",
    }

    state_file = _STAGE_STATE_FILE.get(stage, "train_state.txt")
    optim_file = _STAGE_OPTIM_FILE.get(stage, "ckpt_optim.safetensors")

    state_path = os.path.join(ckpt_dir, state_file)
    weights_file = f"ckpt_{stage}.safetensors" if stage == "pretrain" else None
    if not weights_file and os.path.isfile(state_path):
        with open(state_path, encoding='utf-8', errors='replace') as f:
            for line in f:
                if line.startswith("last_ckpt="):
                    weights_file = line.split("=", 1)[1].strip()
                    break
    if not weights_file:
        pattern = os.path.join(ckpt_dir, f"ckpt_{stage}_*.safetensors")
        candidates = glob.glob(pattern)
        if candidates:
            weights_file = os.path.basename(max(candidates, key=os.path.getmtime))
        else:
            weights_file = f"ckpt_{stage}_final.safetensors"

    files = [weights_file, optim_file, state_file]
    if stage == "pretrain":
        files = ["ckpt_pretrain.safetensors", "ckpt_optim.safetensors", "train_state.txt"]
    elif stage.startswith("pretrain_seq"):
        seq_suffix = stage[len("pretrain"):]  # e.g. "_seq4096"
        tagged_w = f"ckpt_pretrain{seq_suffix}.safetensors"
        w_file = tagged_w if os.path.isfile(os.path.join(ckpt_dir, tagged_w)) else "ckpt_pretrain.safetensors"
        files = [w_file, "ckpt_optim.safetensors", "train_state.txt"]
    if os.path.isfile(os.path.join(ckpt_dir, "ntp_phase_history.md")):
        files.append("ntp_phase_history.md")

    if prepare_only:
        print("[PREP] prepare-only mode deprecated, skipping")
        return True

    target_folder = folder_id or os.environ.get('GDRIVE_FOLDER_ID', '') or GDRIVE_FOLDER_ID
    if not target_folder:
        print("[UPLOAD] ERROR: No Drive folder ID configured (set GDRIVE_FOLDER_ID env or --folder_id)",
              file=sys.stderr)
        return False

    key_path = find_token_file()
    if key_path is None:
        print(f"[UPLOAD] Token file '{TOKEN_FILENAME}' not found — skipping", file=sys.stderr)
        print(f"[UPLOAD] Run: python3 scripts/upload_gdrive.py --auth", file=sys.stderr)
        return False

    try:
        from googleapiclient.discovery import build
        creds = get_credentials()
        if creds is None:
            return False
        service = build('drive', 'v3', credentials=creds, cache_discovery=False)
    except Exception as e:
        print(f"[UPLOAD] Auth failed: {e}", file=sys.stderr)
        return False

    if use_zip:
        # ─── ZIP mode: snapshot to temp dir on CKPT_UPLOAD_TMP (or ckpt_dir) + compress + upload ──
        tmp_base = os.environ.get('CKPT_UPLOAD_TMP', '').strip() or os.path.abspath(ckpt_dir)
        os.makedirs(tmp_base, exist_ok=True)
        tmp_dir = tempfile.mkdtemp(prefix='ckpt_upload_', dir=tmp_base)
        try:
            print(f"[UPLOAD] Snapshotting checkpoint in {tmp_dir}...", flush=True)
            t0 = time.time()
            snap_files = []
            for fname in files:
                src = os.path.join(ckpt_dir, fname)
                if not os.path.isfile(src):
                    continue
                dst = os.path.join(tmp_dir, fname)
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
                snap_files.append(fname)
            if not snap_files:
                print(f"[UPLOAD] ERROR: No checkpoint files found in {ckpt_dir} for stage={stage}", file=sys.stderr)
                return False
            print(f"[UPLOAD] Snapshot done ({len(snap_files)} files) in {time.time()-t0:.1f}s")

            zip_name = f"ckpt_step{step}_tok{tokens}.zip"
            zip_path = os.path.join(tmp_dir, zip_name)
            total_bytes = sum(os.path.getsize(os.path.join(tmp_dir, f)) for f in snap_files)
            total_mb = total_bytes / 1e6
            print(f"[UPLOAD] Compressing {total_mb:.0f} MB...", flush=True)
            t0 = time.time()
            compressed_bytes = 0
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
                for fname in snap_files:
                    fpath = os.path.join(tmp_dir, fname)
                    fsize = os.path.getsize(fpath)
                    zf.write(fpath, fname)
                    compressed_bytes += fsize
                    pct = int(compressed_bytes / total_bytes * 100) if total_bytes > 0 else 100
                    bar_filled = min(20, pct // 5)
                    bar = '=' * bar_filled + '>' + '.' * max(0, 20 - bar_filled - 1)
                    print(f"\r[UPLOAD] Compress [{bar}] {pct}% | {fname} ({fsize/1e6:.0f} MB)", end='', flush=True)
            zip_size = os.path.getsize(zip_path) / 1e6
            print(f"\r[UPLOAD] Compress [====================] 100% | {zip_size:.0f} MB in {time.time()-t0:.0f}s ✓{'':30}")

            gdrive_zip_name = 'checkpoint_latest.zip' if stage == 'pretrain' else f'checkpoint_{stage}.zip'
            max_retries = 2
            for attempt in range(max_retries + 1):
                try:
                    fid, action = upload_file_to_drive(service, zip_path, target_folder,
                                                       filename=gdrive_zip_name)
                    print(f"[UPLOAD] Done: {gdrive_zip_name} {action} on Google Drive (step={step})")
                    return True
                except Exception as e:
                    if attempt < max_retries:
                        print(f"\n[UPLOAD] Retry {attempt+1}/{max_retries} after error: {e}")
                        time.sleep(3)
                    else:
                        print(f"\n[UPLOAD] Failed after {max_retries+1} attempts: {e}", file=sys.stderr)
                        return False
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    else:
        # ─── Individual file mode ─────────────────────────────────────────
        uploaded = 0
        failed = 0
        primary_weights = files[0]
        primary_ok = False
        for fname in files:
            src = os.path.join(ckpt_dir, fname)
            if not os.path.isfile(src):
                continue
            try:
                upload_file_to_drive(service, src, target_folder)
                uploaded += 1
                if fname == primary_weights:
                    primary_ok = True
            except Exception as e:
                failed += 1
                print(f"[UPLOAD] Failed {fname}: {e}", file=sys.stderr)

        meta_path = os.path.join(ckpt_dir, '_upload_meta.txt')
        with open(meta_path, 'w', encoding='utf-8') as f:
            f.write(f"step={step}\ntokens={tokens}\n")
            f.write(f"timestamp={time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        try:
            upload_file_to_drive(service, meta_path, target_folder)
        except Exception:
            pass

        print(f"[UPLOAD] Done: {uploaded}/{len(files)} files (failed={failed}, step={step}, tok={tokens})")
        return primary_ok and failed == 0

def upload_eval_log(path, step, tokens, folder_id=None, remote_name='eval_log.txt'):
    """Upload an eval report (.txt/.md/.json) to Drive (best-effort, non-fatal)."""
    try:
        if not os.path.isfile(path):
            print(f"[EVAL-UPLOAD] File not found: {path} — skipping", file=sys.stderr)
            return False

        target_folder = folder_id or os.environ.get('GDRIVE_FOLDER_ID', '') or GDRIVE_FOLDER_ID
        if not target_folder:
            print("[EVAL-UPLOAD] No GDRIVE_FOLDER_ID configured — skipping", file=sys.stderr)
            return False

        key_path = find_token_file()
        if key_path is None:
            print(f"[EVAL-UPLOAD] Token '{TOKEN_FILENAME}' not found — skipping",
                  file=sys.stderr)
            return False

        from googleapiclient.discovery import build
        creds = get_credentials()
        if creds is None:
            print("[EVAL-UPLOAD] No credentials — skipping", file=sys.stderr)
            return False
        service = build('drive', 'v3', credentials=creds, cache_discovery=False)

        size_kb = os.path.getsize(path) / 1024.0
        upload_file_to_drive(service, path, target_folder, filename=remote_name)
        print(f"[EVAL-UPLOAD] {remote_name} ({size_kb:.1f} KB) "
              f"synced (step={step}, tok={tokens})")
        return True

    except Exception as e:
        print(f"[EVAL-UPLOAD] Failed: {e} — continuing", file=sys.stderr)
        return False


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--auth', action='store_true', help='Run OAuth2 flow (once, locally)')
    p.add_argument('--ckpt_dir', default='.')
    p.add_argument('--step', type=int, default=0)
    p.add_argument('--tokens', type=int, default=0)
    p.add_argument('--folder_id', default=None, help='Override GDRIVE_FOLDER_ID')
    p.add_argument('--zip', action='store_true', help='Compress to zip before upload')
    p.add_argument('--stage', default='pretrain',
                   help='Stage tag for file selection [pretrain, pretrain_seq4096.., sft, dpo, rl]')
    p.add_argument('--prepare-only', action='store_true', dest='prepare_only',
                   help='Only snapshot+zip, do not upload')
    p.add_argument('--eval_log', default=None, metavar='PATH',
                   help='Upload an eval report (.txt/.md/.json) instead of a checkpoint')
    p.add_argument('--eval_name', default='eval_log.txt',
                   help='Remote filename on Google Drive for --eval_log [eval_log.txt]')
    args = p.parse_args()

    if args.auth:
        do_auth_flow()
        sys.exit(0)

    if args.eval_log:
        try:
            upload_eval_log(args.eval_log, args.step, args.tokens, args.folder_id,
                            remote_name=args.eval_name)
        except Exception as e:
            print(f"[EVAL-UPLOAD] Unexpected error: {e}", file=sys.stderr)
        sys.exit(0)

    ok = upload(args.ckpt_dir, args.step, args.tokens, args.folder_id,
                use_zip=args.zip, prepare_only=args.prepare_only, stage=args.stage)
    sys.exit(0 if ok else 1)
