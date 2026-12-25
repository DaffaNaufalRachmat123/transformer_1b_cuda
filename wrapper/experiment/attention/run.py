"""Linux launch probe -> MLX -> Linux output buffers vs dense FP64 oracle."""
import base64
import io
from pathlib import Path
import struct
import subprocess
import tarfile

import mlx.core as mx
import numpy as np
from worker import attention

HERE = Path(__file__).resolve().parent
B, S, H, KV, D = 2, 7, 20, 5, 64
Q = (B, S, H, D)
K = (B, S, KV, D)
L = (B, H, S)
OUTPUTS = [(Q, '<f2'), (L, '<f4'), (Q, '<f4'), (K, '<f4'), (K, '<f4')]
NAMES = ['O', 'LSE', 'dQ', 'dK', 'dV']
GUEST = '''set -eu
cd /tmp
IFS= read -r bundle
printf %s "$bundle" | base64 -d | tar xzf -
gcc -Wall -Wextra -Werror -O2 -DMLX_BRIDGE -shared -fPIC cpu.c -Wl,-soname,libcudart.so.12,--version-script=exports.map -o libcudart.so.12
gcc -Wall -Wextra -Werror -O2 probe.c -L. -l:libcudart.so.12 -o probe
exec 3>&1 1>&2
LD_LIBRARY_PATH=/tmp exec ./probe
'''


def oracle(inputs):
    q, k, v, dy, dk, dv = (x.astype(np.float64) for x in inputs)
    o, lse, dq = np.empty(Q), np.empty(L), np.empty(Q)
    for b in range(B):
        for h in range(H):
            g = h // (H//KV)
            query, key, val, grad = q[b,:,h], k[b,:,g], v[b,:,g], dy[b,:,h]
            scores = query @ key.T / np.sqrt(D)
            scores[np.triu_indices(S, 1)] = -np.inf
            normalizer = np.logaddexp.reduce(scores, axis=1)
            p = np.exp(scores-normalizer[:,None]); out = p @ val
            # Alternative gradient identity uses the unrounded FP64 output.
            ds = p*(grad @ val.T - (grad*out).sum(axis=1, keepdims=True))/np.sqrt(D)
            o[b,:,h], lse[b,h], dq[b,:,h] = out, normalizer, ds @ key
            dk[b,:,g] += ds.T @ query; dv[b,:,g] += p.T @ grad
    return o, lse, dq, dk, dv


def run(bundle, inputs, fault=None):
    cmd = ['docker','run','--rm','-i','--platform','linux/amd64','--network','none',
           '--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
           '--user','65534:65534','--memory','512m','--pids-limit','64','--tmpfs',
           '/tmp:rw,exec,size=64m','gcc:13-bookworm','sh','-c',GUEST]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        def take(shape, dtype):
            n = int(np.prod(shape))*np.dtype(dtype).itemsize
            return np.frombuffer(p.stdout.read(n), dtype=dtype).reshape(shape)
        try:
            p.stdin.write(bundle+b'\n'+b''.join(x.tobytes() for x in inputs)); p.stdin.flush()
            for op in (7, 8):
                hdr = struct.unpack('<5If', p.stdout.read(24))
                if hdr != (op,B,S,H,KV,0.125):
                    raise RuntimeError(f'unexpected launch: {hdr}')
                def gpu(shape, dtype='<f2'):
                    return mx.array(take(shape, dtype)).astype(mx.float32)
                q,k,v = gpu(Q),gpu(K),gpu(K)
                back = (gpu(Q),gpu(L,'<f4'),gpu(K,'<f4'),gpu(K,'<f4')) if op==8 else None
                result = attention(q,k,v,hdr[-1],back,fault)
                mx.eval(*result)
                p.stdin.write(b''.join(np.asarray(x).tobytes() for x in result)); p.stdin.flush()
            out = [take(shape,dtype) for shape,dtype in OUTPUTS]
        finally:
            p.stdin.close()
        if p.stdout.read(1) or p.wait(timeout=30):
            raise RuntimeError('guest failed')
    return out


def compare(out, ref):
    errors = [np.abs(x-y) for x,y in zip(out,ref)]
    # O: half-store rounding plus FP32 arithmetic. All other buffers: FP32.
    limits = [(3e-7,5e-4)] + [(2e-6,3e-6)]*4
    bad = {name for name,err,y,(atol,rtol) in zip(NAMES,errors,ref,limits)
           if not np.all(err <= atol+rtol*np.abs(y))}
    return bad, [float(e.max()) for e in errors]


def main():
    if not mx.metal.is_available():
        raise SystemExit('Metal GPU required')
    mx.set_default_device(mx.gpu)
    rng = np.random.default_rng(411)
    data = [rng.normal(0,.5,shape).astype('<f2') for shape in (Q,K,K,Q)]
    data += [rng.uniform(-.125,.125,K).astype('<f4') for _ in range(2)]
    tarbuf = io.BytesIO()
    with tarfile.open(fileobj=tarbuf,mode='w:gz') as t:
        for f in (HERE/'probe.c', *(HERE.parent/n for n in ('cpu.c','mlx_bridge.h','exports.map'))):
            t.add(f,arcname=f.name)
    bundle = base64.b64encode(tarbuf.getvalue()); ref = oracle(data)
    base = run(bundle,data); bad, err = compare(base,ref)
    print('MLX:',mx.device_info()['device_name'],'max_abs:',dict(zip(NAMES,err)),flush=True)
    if bad: raise RuntimeError(f'failed oracle: {bad}')
    changed = [x.copy() for x in data]
    for x in changed[:3]: x[:,3:] *= -2
    changed[3][:,3:] = 0  # upstream gradients only on prefix
    check = run(bundle,changed)
    if compare(check,oracle(changed))[0]: raise RuntimeError('perturbed oracle mismatch')
    for x,y in [(base[0][:,:3],check[0][:,:3]),(base[1][:,:,:3],check[1][:,:,:3]),
                (check[2][:,3:],np.zeros_like(check[2][:,3:])),
                (check[3][:,3:],data[4][:,3:]),(check[4][:,3:],data[5][:,3:])]:
        np.testing.assert_array_equal(x,y)
    print('PASS prefix invariance and no future gradients')
    for fault,must_fail in [('mask','O'),('mapping','O'),('drop','dV')]:
        bad,_ = compare(run(bundle,data,fault),ref)
        if must_fail not in bad or (fault=='drop' and bad!={'dK','dV'}):
            raise RuntimeError(f'negative control {fault}: {bad}')
        print(f'DETECTED {fault}:', ', '.join(sorted(bad)))


if __name__=='__main__':
    main()
