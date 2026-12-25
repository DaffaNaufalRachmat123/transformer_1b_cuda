"""Synthetic Linux cuBLAS ABI probe -> native macOS MLX GPU."""
import base64
import io
from pathlib import Path
import struct
import subprocess
import tarfile
import tempfile

import mlx.core as mx
import numpy as np

HEADER = struct.Struct('<5I')
GUEST = '''set -eu
cd /tmp
IFS= read -r bundle
printf %s "$bundle" | base64 -d | tar xzf -
echo 'libcublas.so.12 { global: cublasGemmEx; local: *; };' > exports.map
gcc -Wall -Wextra -Werror -O2 -shared -fPIC shim.c -Wl,-soname,libcublas.so.12,--version-script=exports.map -o libcublas.so.12
gcc -Wall -Wextra -Werror -O2 probe.c -L. -l:libcublas.so.12 -o probe
exec 3>&1 1>&2
LD_LIBRARY_PATH=/tmp exec ./probe
'''


def run(bundle, corrupt):
    cmd = ['docker', 'run', '--rm', '-i', '--platform', 'linux/amd64', '--network', 'none',
           '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
           '--user', '65534:65534', '--pids-limit', '64', '--memory', '512m',
           '--tmpfs', '/tmp:rw,exec,size=64m', 'gcc:13-bookworm', 'sh', '-c', GUEST]
    with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=log) as proc:
        calls = 0
        try:
            proc.stdin.write(bundle+b'\n'); proc.stdin.flush()
            while header := proc.stdout.read(HEADER.size):
                ta, tb, m, n, k = HEADER.unpack(header)
                if max(ta,tb)>1 or not 1<=min(m,n,k)<=max(m,n,k)<=4096:
                    raise ValueError('unsupported dimensions')

                def column(rows, cols):
                    raw = proc.stdout.read(2*rows*cols)
                    x = np.frombuffer(raw, '<f2').reshape(cols, rows)
                    # Inject a real layout bug rather than adjusting the verdict.
                    return mx.array(x.reshape(rows, cols) if corrupt else x.T).astype(mx.float32)

                a = column(k, m).T if ta else column(m, k)
                b = column(n, k).T if tb else column(k, n)
                c = (a @ b).T.astype(mx.float16)
                mx.eval(c)
                proc.stdin.write(np.asarray(c).tobytes()); proc.stdin.flush(); calls += 1
        finally:
            proc.stdin.close(); proc.wait(timeout=30)
            log.seek(0); report = log.read().decode(); print(report, end='')
    if corrupt:
        if not (proc.returncode == 1 and calls == 1 and 'MISMATCH layout-NN' in report):
            raise RuntimeError('wrong-layout control not detected')
    elif proc.returncode or calls != 7:
        raise RuntimeError('GEMM probe failed')


if __name__ == '__main__':
    if not mx.metal.is_available():
        raise SystemExit('MLX Metal GPU required')
    mx.set_default_device(mx.gpu)
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode='w:gz') as tar:
        for name in ('abi.h', 'shim.c', 'probe.c'):
            tar.add(Path(__file__).with_name(name), arcname=name)
    for corrupt in (False, True):
        print(f'{mx.default_device()} wrong_layout={corrupt}', flush=True)
        run(base64.b64encode(payload.getvalue()), corrupt)
