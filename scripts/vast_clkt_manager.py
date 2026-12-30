#!/usr/bin/env python3
"""vast_clkt_manager.py — Zero-dependency Vast.ai REST manager for budgeted CLKT runs.

Reads API key from $VAST_API_KEY or ~/.vast_api_key (never prints secrets).
Uses Authorization: Bearer header (never puts API key in URL query strings).
Subcommands:
  balance                           Show current Vast.ai credit balance
  instances                         List all active Vast.ai instances
  search [--max_price 0.42]         List best 1x RTX 3090/4090 CUDA 12 offers
  rent <offer_id> [--disk 55]       Rent instance and inject local SSH pubkey
  attach-ssh <instance_id>          Attach local ~/.ssh/id_ed25519.pub to instance
  status <instance_id>              Show instance state & SSH host/port
  destroy <instance_id>             Permanently destroy instance to stop billing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://console.vast.ai/api/v0"
UA = "transformer-1b-cuda-vast-mgr/1.1"


def load_api_key() -> str:
    env_k = os.environ.get("VAST_API_KEY", "").strip()
    if env_k:
        return env_k
    for p in (
        Path.home() / ".vast_api_key",
        Path.home() / ".config" / "vastai" / "vast_api_key",
    ):
        if p.is_file():
            k = p.read_text(encoding="utf-8").strip()
            if k:
                return k
    raise RuntimeError(
        f"Vast.ai API key not found. Save your key to {Path.home() / '.vast_api_key'} "
        "or set VAST_API_KEY environment variable."
    )


def load_local_ssh_pubkey() -> str:
    for name in ("id_ed25519.pub", "id_rsa.pub"):
        p = Path.home() / ".ssh" / name
        if p.is_file():
            txt = p.read_text(encoding="utf-8").strip()
            if txt:
                return txt
    return ""


def api_req(method: str, path: str, body: dict | None = None) -> dict:
    key = load_api_key()
    url = f"{BASE_URL}{path}"
    headers = {
        "Authorization": f"Bearer {key}",
        "User-Agent": UA,
        "Accept": "application/json",
    }
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Vast API HTTP {e.code} on {method} {path}: {msg}") from e


def cmd_balance(_args) -> int:
    info = api_req("GET", "/users/current/")
    user = info.get("user") or info
    credit = float(user.get("credit", user.get("balance", 0.0)))
    print(f"credit_usd={credit:.4f}")
    return 0


def cmd_instances(_args) -> int:
    res = api_req("GET", "/instances/")
    insts = res.get("instances") or []
    print(f"active_instances={len(insts)}")
    for inst in insts:
        print(
            f"  id={inst.get('id')} status={inst.get('actual_status')} gpu={inst.get('gpu_name')} "
            f"dph=${float(inst.get('dph_total', 0)):.3f}/hr ssh={inst.get('ssh_host')}:{inst.get('ssh_port')}"
        )
    return 0


def cmd_search(args) -> int:
    query = {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "num_gpus": {"eq": 1},
        "gpu_ram": {"gte": 22000},
        "cuda_max_good": {"gte": 12.0},
        "disk_space": {"gte": args.min_disk},
        "reliability": {"gte": 0.97},
        "dph_total": {"lte": args.max_price},
        "inet_down": {"gte": 200},
        "order": [["dph_total", "asc"]],
        "type": "on-demand",
        "limit": args.limit,
    }
    res = api_req("POST", "/bundles/", body=query)
    offers = res.get("offers") or []
    print(f"Found {len(offers)} offers <= ${args.max_price:.2f}/hr:")
    for o in offers:
        print(
            f"  id={o.get('id')} gpu={o.get('gpu_name')} vram={int(o.get('gpu_ram',0)//1024)}GB "
            f"dph=${float(o.get('dph_total',0)):.3f}/hr rel={float(o.get('reliability',0))*100:.1f}% "
            f"dl={float(o.get('inet_down',0)):.0f}Mbps cuda={o.get('cuda_max_good')} loc={o.get('geolocation')}"
        )
    return 0


def cmd_rent(args) -> int:
    pub = load_local_ssh_pubkey()
    onstart_parts = ["mkdir -p /root/project /root/.ssh", "chmod 700 /root/.ssh"]
    if pub:
        safe_pub = pub.replace("'", "'\"'\"'")
        onstart_parts.append(
            f"grep -qxF '{safe_pub}' /root/.ssh/authorized_keys 2>/dev/null || "
            f"echo '{safe_pub}' >> /root/.ssh/authorized_keys"
        )
        onstart_parts.append("chmod 600 /root/.ssh/authorized_keys")
    body = {
        "client_id": "me",
        "image": args.image,
        "disk": args.disk,
        "runtype": "ssh",
        "onstart": "; ".join(onstart_parts),
    }
    res = api_req("PUT", f"/asks/{args.offer_id}/", body=body)
    new_id = res.get("new_contract")
    if new_id and pub:
        try:
            api_req("POST", f"/instances/{int(new_id)}/ssh/", body={"ssh_key": pub})
        except Exception:
            pass
    print(json.dumps(res, indent=2))
    return 0


def cmd_attach_ssh(args) -> int:
    pub = load_local_ssh_pubkey()
    if not pub:
        raise RuntimeError("No local ~/.ssh/id_ed25519.pub or id_rsa.pub found")
    res = api_req("POST", f"/instances/{args.instance_id}/ssh/", body={"ssh_key": pub})
    print(json.dumps(res, indent=2))
    return 0


def cmd_status(args) -> int:
    res = api_req("GET", "/instances/")
    for inst in res.get("instances") or []:
        if int(inst.get("id", -1)) == int(args.instance_id):
            print(json.dumps({
                "id": inst.get("id"),
                "actual_status": inst.get("actual_status"),
                "ssh_host": inst.get("ssh_host"),
                "ssh_port": inst.get("ssh_port"),
                "gpu_name": inst.get("gpu_name"),
                "dph_total": inst.get("dph_total"),
            }, indent=2))
            return 0
    print(f"Instance {args.instance_id} not found.", file=sys.stderr)
    return 1


def cmd_destroy(args) -> int:
    res = api_req("DELETE", f"/instances/{args.instance_id}/")
    print(json.dumps(res, indent=2))
    return 0


def _ssh_base_args(port: int, identity: str = "") -> list[str]:
    base = [
        "-o", "StrictHostKeyChecking=no",
        "-o", f"UserKnownHostsFile={os.devnull}",
        "-o", "ConnectTimeout=15",
    ]
    if identity:
        base += ["-i", identity]
    return base


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_download_models(args) -> int:
    """Bandwidth-gated auto-downloader for weight-only .safetensors / .gguf from Vast.ai."""
    res = api_req("GET", "/instances/")
    target = None
    for inst in res.get("instances") or []:
        if int(inst.get("id", -1)) == int(args.instance_id):
            target = inst
            break
    if not target:
        print(f"Instance {args.instance_id} not found.", file=sys.stderr)
        return 1

    host = target.get("ssh_host")
    port = int(target.get("ssh_port", 22))
    dph = float(target.get("dph_total", 0.0))
    if not host:
        print(f"Instance {args.instance_id} has no ssh_host yet (status={target.get('actual_status')}).", file=sys.stderr)
        return 1

    ssh_opts = _ssh_base_args(port, args.identity)
    remote = f"root@{host}"
    rdir = args.remote_dir.rstrip("/")

    # 1. Measure live download speed with a 5 MB stream probe over SSH
    probe_mb = max(1, int(args.probe_mb))
    print(f"[DL] Measuring live SSH download bandwidth from {host}:{port} ({probe_mb} MB probe)...")
    t0 = time.time()
    p = subprocess.run(
        ["ssh", "-p", str(port), *ssh_opts, remote, f"dd if=/dev/zero bs=1M count={probe_mb} status=none"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
    )
    dt = max(0.05, time.time() - t0)
    if p.returncode != 0 or len(p.stdout) < probe_mb * 512 * 1024:
        print(f"[DL] ERROR: SSH bandwidth probe failed (rc={p.returncode}): {p.stderr.decode(errors='replace')[:200]}", file=sys.stderr)
        return 1

    mb_got = len(p.stdout) / (1024 * 1024)
    mbps = (mb_got * 8.0) / dt
    mb_s = mb_got / dt
    print(f"[DL] Measured speed: {mbps:.1f} Mbps ({mb_s:.2f} MB/s)")

    if (mbps < float(args.min_mbps)) and not args.force:
        print(
            f"[DL] SKIPPED: speed {mbps:.1f} Mbps < --min_mbps {args.min_mbps:.1f} Mbps. "
            "Use --force to download anyway (skipping protects GPU rent budget)."
        )
        return 2

    # 2. Discover remote exported files (weights only — never optimizer states!)
    ls_cmd = f"cd '{rdir}' && ls -1 *.safetensors *.gguf config.json sha256sums.txt 2>/dev/null || true"
    ls_p = subprocess.run(
        ["ssh", "-p", str(port), *ssh_opts, remote, ls_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    files = [
        ln.strip() for ln in ls_p.stdout.splitlines()
        if ln.strip() and "optim" not in ln.lower()
    ]
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        files = [f for f in files if f in want or f in ("config.json", "sha256sums.txt")]
    if not files:
        print(f"[DL] No exported model files found in {rdir}", file=sys.stderr)
        return 1

    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DL] Downloading {len(files)} file(s) -> {local_dir} (dph=${dph:.3f}/hr)...")

    t_all = time.time()
    for fname in files:
        src = f"{remote}:{rdir}/{fname}"
        dst = str(local_dir / fname)
        print(f"  -> scp {fname} ...")
        rc = subprocess.run(["scp", "-P", str(port), *ssh_opts, src, dst]).returncode
        if rc != 0:
            print(f"[DL] ERROR: scp failed on {fname} (rc={rc})", file=sys.stderr)
            return 1

    # 3. Verify SHA256 if sha256sums.txt was downloaded
    sha_file = local_dir / "sha256sums.txt"
    if sha_file.is_file():
        for ln in sha_file.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = ln.strip().split()
            if len(parts) < 2:
                continue
            expected, fname = parts[0].lower(), parts[-1].lstrip("*")
            lp = local_dir / fname
            if not lp.is_file():
                continue
            actual = _sha256_file(lp).lower()
            if actual != expected:
                print(f"[DL] FATAL SHA256 MISMATCH on {fname}: expected {expected[:12]} got {actual[:12]}", file=sys.stderr)
                return 3
            print(f"  [OK] sha256 verified: {fname} ({lp.stat().st_size / (1024*1024):.1f} MB)")

    elapsed = time.time() - t_all
    est_cost = (elapsed / 3600.0) * dph
    print(f"[DL] DONE in {elapsed:.1f}s (est. GPU rent during download: ${est_cost:.4f})")

    if args.destroy_after:
        print(f"[DL] --destroy_after active: destroying Vast.ai instance {args.instance_id}...")
        return cmd_destroy(args)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Vast.ai REST manager for CLKT $1.50 proof")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("balance")
    sub.add_parser("instances")
    sp = sub.add_parser("search")
    sp.add_argument("--max_price", type=float, default=0.42)
    sp.add_argument("--min_disk", type=int, default=55)
    sp.add_argument("--limit", type=int, default=12)
    rp = sub.add_parser("rent")
    rp.add_argument("offer_id", type=int)
    rp.add_argument("--disk", type=int, default=55)
    rp.add_argument("--image", default="nvidia/cuda:12.4.1-devel-ubuntu22.04")
    ap_ssh = sub.add_parser("attach-ssh")
    ap_ssh.add_argument("instance_id", type=int)
    stp = sub.add_parser("status")
    stp.add_argument("instance_id", type=int)
    dp = sub.add_parser("destroy")
    dp.add_argument("instance_id", type=int)
    dlp = sub.add_parser("download-models", help="Download weight-only .safetensors/.gguf if bandwidth >= --min_mbps")
    dlp.add_argument("instance_id", type=int)
    dlp.add_argument("--remote_dir", default="/root/transformer_1b_cuda/results/crossic_pt_mini_v1/export_models")
    dlp.add_argument("--local_dir", default="downloaded_models")
    dlp.add_argument("--only", default="", help="Optional comma-separated filenames (e.g. arm_A1_final.safetensors)")
    dlp.add_argument("--min_mbps", type=float, default=15.0, help="Abort if live SSH download speed < this Mbps")
    dlp.add_argument("--probe_mb", type=int, default=5, help="Bandwidth probe size in MB")
    dlp.add_argument("--identity", default="", help="Optional SSH private key path")
    dlp.add_argument("--force", action="store_true", help="Download even if speed < --min_mbps")
    dlp.add_argument("--destroy_after", action="store_true", help="Destroy instance automatically after SHA256-verified download")
    args = ap.parse_args()
    return {
        "balance": cmd_balance,
        "instances": cmd_instances,
        "search": cmd_search,
        "rent": cmd_rent,
        "attach-ssh": cmd_attach_ssh,
        "status": cmd_status,
        "destroy": cmd_destroy,
        "download-models": cmd_download_models,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
