"""Run the original Linux grad_check with synchronous MLX GPU kernel dispatch."""
import base64
from collections import Counter
import hashlib
import io
import os
from pathlib import Path
import struct
import subprocess
import tarfile
import tempfile

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / 'artifacts/63050345/grad_check'
DIGEST = '28f017d222bcf43c44dd2b1d93a23bf6b895cc8c307125b7e5aeb4dd39396080'
HEADER = struct.Struct('<5If')
GUEST = '''set -eu
cd /tmp
IFS= read -r bundle
printf %s "$bundle" | base64 -d | tar xzf -
echo '%s  grad_check' | sha256sum -c - >&2
gcc -std=gnu11 -O2 -Wall -Wextra -Werror -DMLX_BRIDGE -shared -fPIC cpu.c \
    -Wl,-soname,libcudart.so.12,--version-script=exports.map -o libcudart.so.12
exec 3>&1 1>&2
LD_LIBRARY_PATH=/tmp exec ./grad_check
''' .replace("'%s  grad_check'", f"'{DIGEST}  grad_check'")


def dispatch(header, reader, bad_rope):
    op, b, s, h, d, eps = HEADER.unpack(header)
    if op > 6 or min(b, s, h, d) < 1 or b*s*h*d > 65536:
        raise ValueError('invalid fixture request')

    def take(shape, dtype='<f2'):
        length = int(np.prod(shape)) * np.dtype(dtype).itemsize
        data = reader.read(length)
        if len(data) != length:
            raise EOFError('truncated kernel input')
        return mx.array(np.frombuffer(data, dtype=dtype).reshape(shape)).astype(mx.float32)

    def rms_mean(x):
        # Mirror 256 lane-local sums followed by the binary reduction tree.
        lanes = mx.zeros((b*s, 256), dtype=mx.float32)
        for j in range(0, d, 256):
            part = x[:, j:j+256]
            lanes = lanes + mx.pad(part, [(0, 0), (0, 256-part.shape[1])])
        for width in (128, 64, 32, 16, 8, 4, 2, 1):
            lanes = lanes[:, :width] + lanes[:, width:2*width]
        return lanes / d

    if op in (0, 1):
        shape = (b*s, d)
        x, gamma = take(shape), take((d,))
        if op == 0:
            inv = mx.rsqrt(rms_mean(x*x) + eps)
            norm = x * inv
            result = [norm * gamma, inv, norm]
        else:
            inv, norm, dg = take((b*s, 1)), take(shape), take((d,), '<f4')
            dy_g = x * gamma
            result = [(dy_g - norm*rms_mean(dy_g*norm))*inv, dg + mx.sum(x*norm, axis=0)]
    elif op == 2:
        result = [take((d,), '<f4')]
    elif op == 3:
        g, u = take((d,)), take((d,))
        silu = u / (1 + mx.exp(-u))
        result = [g*silu, silu]
    elif op == 4:
        dy, g, u, silu = [take((d,)) for _ in range(4)]
        result = [dy*silu, dy*g*(silu + (1-silu)/(1+mx.exp(-u)))]
    else:
        x = take((b, s, h, d//2, 2))
        cs, sn = [take((1, s, 1, d//2), '<f4') for _ in range(2)]
        if op == 6 and not bad_rope:
            sn = -sn
        a, v = x[..., 0], x[..., 1]
        result = [mx.stack([a*cs - v*sn, a*sn + v*cs], axis=-1)]

    result = [v.astype(mx.float32 if op == 1 and i == 1 else mx.float16)
              for i, v in enumerate(result)]
    mx.eval(*result)
    return op, b''.join(np.asarray(v).tobytes() for v in result)


def run(bundle, negative):
    cmd = ['docker', 'run', '-i', '--rm', '--platform', 'linux/amd64', '--network', 'none',
           '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
           '--user', '65534:65534', '--memory', '512m', '--pids-limit', '64',
           '--tmpfs', '/tmp:rw,exec,size=64m', os.getenv('WRAPPER_CC_IMAGE', 'gcc:13-bookworm'),
           'sh', '-c', GUEST]
    counts = Counter()
    with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=log) as proc:
        try:
            proc.stdin.write(bundle + b'\n'); proc.stdin.flush()
            while header := proc.stdout.read(HEADER.size):
                op, response = dispatch(header, proc.stdout, negative)
                proc.stdin.write(response); proc.stdin.flush(); counts[op] += 1
        finally:
            proc.stdin.close(); proc.wait(timeout=30)
            log.seek(0); report = log.read().decode(errors='replace'); print(report, end='')
    if counts != {0:8, 1:1, 2:1, 3:1, 4:1, 5:1, 6:1}:
        raise RuntimeError(f'unexpected kernel coverage: {counts}')
    if negative:
        ok = proc.returncode == 1 and '1 CHECK(S) FAILED' in report and any(
            'R^T(R(v))' in ln and 'FAIL' in ln for ln in report.splitlines())
    else:
        ok = proc.returncode == 0 and 'ALL CHECKS PASSED' in report
    if not ok:
        raise RuntimeError('unexpected grad_check result')
    print(f'MLX GPU: {sum(counts.values())} launches, 7 kernels; negative={negative}', flush=True)


if __name__ == '__main__':
    if not mx.metal.is_available():
        raise SystemExit('Metal GPU unavailable; no CPU fallback')
    mx.set_default_device(mx.gpu)
    print('MLX device:', mx.default_device(), flush=True)
    if hashlib.sha256(FIXTURE.read_bytes()).hexdigest() != DIGEST:
        raise SystemExit('fixture hash mismatch')
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode='w:gz') as tar:
        for f in (FIXTURE, HERE/'cpu.c', HERE/'exports.map', HERE/'mlx_bridge.h'):
            tar.add(f, arcname=f.name)
    bundle = base64.b64encode(payload.getvalue())
    for negative in (False, True):
        run(bundle, negative)
