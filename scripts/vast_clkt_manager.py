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
import json
import os
import sys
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
    args = ap.parse_args()
    return {
        "balance": cmd_balance,
        "instances": cmd_instances,
        "search": cmd_search,
        "rent": cmd_rent,
        "attach-ssh": cmd_attach_ssh,
        "status": cmd_status,
        "destroy": cmd_destroy,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
