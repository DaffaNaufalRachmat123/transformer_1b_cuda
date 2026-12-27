#!/usr/bin/env python3
"""
download_gdrive.py - pulihkan checkpoint dari Google Drive (untuk resume).

    python3 scripts/download_gdrive.py --ckpt_dir /workspace/checkpoints

Dipakai otomatis oleh remote.sh (mode interruptible Vast) saat instance
dinyalakan ulang dan checkpoint lokal tidak ada / hilang: zip
`checkpoint_latest.zip` (atau `checkpoint_{stage}.zip`) diunduh dari folder
Drive yang sama dengan upload_gdrive.py, diverifikasi, diekstrak ke --ckpt_dir,
lalu training melanjutkan dari step terakhir.

Menggunakan token/kredensial yang sama dengan upload_gdrive.py, jadi tidak
perlu setup tambahan. Folder bisa dioverride lewat env GDRIVE_FOLDER_ID atau
--folder_id (default: konstanta GDRIVE_FOLDER_ID di upload_gdrive.py, yang
sudah di-patch oleh tools/patch_source.py sesuai .env saat packaging).
"""
import argparse, os, shutil, stat, sys, tempfile, time, zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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


def die(msg):
    print(f"[DOWNLOAD] GAGAL: {msg}", file=sys.stderr)
    sys.exit(1)


def connect():
    try:
        import upload_gdrive
    except ImportError:
        die("upload_gdrive.py tidak ditemukan di folder yang sama")
    token = upload_gdrive.find_token_file()
    if token is None:
        die("token Google Drive (gdrive_token.json) tidak ditemukan")
    creds = upload_gdrive.get_credentials()
    if creds is None:
        die("kredensial Google Drive tidak valid / gagal refresh")
    from googleapiclient.discovery import build
    service = build("drive", "v3", credentials=creds, cache_discovery=False)
    return upload_gdrive, service


def _escape_drive_q(s):
    return str(s).replace("\\", "\\\\").replace("'", "\\'")


def find_remote_zip(service, folder_id, zip_name):
    q = (f"name='{_escape_drive_q(zip_name)}' and "
         f"'{_escape_drive_q(folder_id)}' in parents and trashed=false")
    res = service.files().list(q=q, orderBy="modifiedTime desc",
                               fields="files(id,name,size,modifiedTime)",
                               spaces="drive", supportsAllDrives=True,
                               includeItemsFromAllDrives=True).execute()
    files = res.get("files", [])
    if not files:
        return None
    return files[0]


def download(service, file_id, zip_path, max_retries=4):
    from googleapiclient.http import MediaIoBaseDownload

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            request = service.files().get_media(fileId=file_id, supportsAllDrives=True)
            t0 = time.time()
            with open(zip_path, "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request, chunksize=32 * 1024 * 1024)
                done = False
                while not done:
                    status, done = downloader.next_chunk(num_retries=5)
                    if status:
                        pct = int(status.progress() * 100)
                        got_mb = status.resumable_progress / 1e6
                        if status.total_size:
                            size_mb = status.total_size / 1e6
                            spd = got_mb / max(time.time() - t0, 1e-6)
                            bar_filled = min(20, pct // 5)
                            bar = "=" * bar_filled + ">" + "." * max(0, 19 - bar_filled)
                            print(f"\r[DOWNLOAD] [{bar}] {pct}% | {got_mb:.0f}/{size_mb:.0f} MB | {spd:.1f} MB/s",
                                  end="", flush=True)
            final_mb = os.path.getsize(zip_path) / 1e6
            print(f"\r[DOWNLOAD] selesai: {final_mb:.1f} MB dalam {time.time()-t0:.0f}s{' '*30}")
            return
        except Exception as e:
            last_err = e
            print(f"\n[DOWNLOAD] Retry {attempt}/{max_retries} setelah error: {e}", file=sys.stderr)
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 16))
    die(f"Gagal mengunduh setelah {max_retries} percobaan: {last_err}")


def safe_extract_zip(zip_path, staging_dir):
    """Extract archive safely into staging_dir, blocking Zip-Slip and symlinks."""
    base_real = os.path.realpath(staging_dir)
    extracted = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith("/") or name.startswith("\\") or ".." in name.replace("\\", "/").split("/"):
                die(f"Zip-Slip terdeteksi pada entry arsip: {name!r}")
            unix_mode = info.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                die(f"Symlink tidak diizinkan di dalam arsip checkpoint: {name!r}")
            if info.is_dir():
                continue
            target = os.path.realpath(os.path.join(base_real, name))
            if not (target == base_real or target.startswith(base_real + os.sep)):
                die(f"Path keluar dari direktori staging: {name!r}")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            extracted.append(os.path.relpath(target, base_real))
    return extracted


def validate_stage_files(staging_dir, stage):
    """Ensure required state/optim/weights files exist and are non-empty."""
    is_pretrain_seq = stage.startswith("pretrain_seq")
    base_stage = "pretrain" if is_pretrain_seq else stage
    state_file = STAGE_STATE_FILES.get(base_stage, "train_state.txt")
    optim_file = STAGE_OPTIM_FILES.get(base_stage, "ckpt_optim.safetensors")

    missing = []
    for req in (state_file, optim_file):
        p = os.path.join(staging_dir, req)
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            missing.append(req)

    if base_stage == "pretrain":
        candidates = ["ckpt_pretrain.safetensors"]
        if is_pretrain_seq:
            candidates.insert(0, f"ckpt_pretrain{stage[len('pretrain'):]}.safetensors")
        if not any(os.path.isfile(os.path.join(staging_dir, c)) and os.path.getsize(os.path.join(staging_dir, c)) > 0
                   for c in candidates):
            missing.append(candidates[0])
    else:
        st_weights = [
            f for f in os.listdir(staging_dir)
            if f.endswith(".safetensors") and f != optim_file and os.path.getsize(os.path.join(staging_dir, f)) > 0
        ]
        if not st_weights:
            missing.append(f"ckpt_{base_stage}_*.safetensors")
    return missing, state_file


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt_dir", default=None, help="tujuan ekstrak (mis. /workspace/checkpoints)")
    ap.add_argument("--out", default=None, help="simpan zip ke path ini TANPA mengekstrak")
    ap.add_argument("--stage", default="pretrain",
                    help="stage: pretrain, pretrain_seq4096.., sft, dpo, phone, rl")
    ap.add_argument("--folder_id", default=None, help="override folder Drive (default: env GDRIVE_FOLDER_ID)")
    ap.add_argument("--tmp_dir", default=None, help="lokasi zip sementara (default: env CKPT_UPLOAD_TMP / sebelah ckpt_dir)")
    ap.add_argument("--no-verify", action="store_true", help="lewati pemeriksaan CRC zip")
    args = ap.parse_args()
    if not args.out and not args.ckpt_dir:
        die("--ckpt_dir wajib (atau pakai --out untuk menyimpan zip saja)")
    valid_stage = args.stage in STAGE_STATE_FILES or args.stage.startswith("pretrain_seq")
    if not valid_stage:
        die(f"--stage tidak valid: {args.stage!r} (gunakan pretrain|pretrain_seq*|sft|dpo|phone|rl)")

    upload_gdrive, service = connect()
    folder_id = args.folder_id or os.environ.get("GDRIVE_FOLDER_ID") or upload_gdrive.GDRIVE_FOLDER_ID
    if not folder_id:
        die("GDRIVE_FOLDER_ID belum diatur (set env GDRIVE_FOLDER_ID atau pass --folder_id)")

    zip_name = "checkpoint_latest.zip" if args.stage == "pretrain" else f"checkpoint_{args.stage}.zip"
    print(f"[DOWNLOAD] mencari '{zip_name}' di folder Drive {folder_id} ...", flush=True)
    info = find_remote_zip(service, folder_id, zip_name)
    if info is None:
        die(f"'{zip_name}' tidak ada di folder Drive (belum pernah diupload?)")

    size_mb = int(info.get("size") or 0) / 1e6
    print(f"[DOWNLOAD] ditemukan: {info['name']} ({size_mb:.1f} MB, diubah {info.get('modifiedTime', '?')})", flush=True)

    tmp_dir = args.tmp_dir or os.environ.get("CKPT_UPLOAD_TMP") or os.path.dirname(os.path.abspath(args.ckpt_dir or args.out or "."))
    os.makedirs(tmp_dir, exist_ok=True)
    zip_path = os.path.join(tmp_dir, f".recover_{os.getpid()}_{zip_name}")
    staging_dir = None

    try:
        download(service, info["id"], zip_path)

        if not args.no_verify:
            print("[DOWNLOAD] verifikasi CRC zip ...", flush=True)
            t0 = time.time()
            with zipfile.ZipFile(zip_path) as zf:
                bad = zf.testzip()
            if bad is not None:
                die(f"CRC rusak di dalam zip: {bad} (unduh ulang)")
            print(f"[DOWNLOAD] CRC OK ({time.time()-t0:.0f}s)", flush=True)

        if args.out:
            out = os.path.abspath(args.out)
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            shutil.move(zip_path, out)
            zip_path = None
            print(f"[DOWNLOAD] zip disimpan: {out} (tidak diekstrak)")
            return

        os.makedirs(args.ckpt_dir, exist_ok=True)
        staging_dir = tempfile.mkdtemp(prefix=".recover_stage_", dir=args.ckpt_dir)
        print(f"[DOWNLOAD] ekstrak aman ke staging {staging_dir} ...", flush=True)
        extracted = safe_extract_zip(zip_path, staging_dir)
        missing, state_file = validate_stage_files(staging_dir, args.stage)
        if missing:
            die("isi zip tidak lengkap, hilang: " + ", ".join(missing))

        # Atomically promote verified files into ckpt_dir
        for rel in extracted:
            src = os.path.join(staging_dir, rel)
            dst = os.path.join(args.ckpt_dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(src, dst)

        state = os.path.join(args.ckpt_dir, state_file)
        if os.path.isfile(state):
            with open(state, encoding="utf-8", errors="replace") as fh:
                head = [next(fh, "").strip() for _ in range(2)]
            print("[DOWNLOAD] checkpoint dipulihkan: " + " | ".join(head))
        print("[DOWNLOAD] OK - training bisa resume dari checkpoint ini")
    finally:
        if staging_dir and os.path.isdir(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)
        if zip_path and os.path.isfile(zip_path):
            try:
                os.remove(zip_path)
            except OSError:
                pass


if __name__ == "__main__":
    main()
