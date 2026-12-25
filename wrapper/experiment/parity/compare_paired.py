"""Usage: python compare_paired.py wrapper/artifacts/63120406"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def diff(x,y):
    if x.dtype!=y.dtype or x.shape!=y.shape or x.dtype not in (np.float16,np.float32):
        raise ValueError('tensor schema mismatch')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('nonfinite inputs')
    u=f'<u{x.itemsize}'; i=np.flatnonzero(x.view(u)!=y.view(u))
    err=np.abs(x.astype(np.float64)-y.astype(np.float64));result=dict(numel=x.size,different=len(i),max_abs=float(err.max()))
    if len(i):
        j=int(i[0]);result.update(first_flat=j,first_values=[float(a.flat[j]) for a in (x,y)],first_bits=[hex(int(a.view(u).flat[j])) for a in (x,y)])
    return result


def compare(path):
    sha=hashlib.sha256((path/'fixture.npz').read_bytes()).hexdigest()
    with np.load(path/'rtx1.npz') as a,np.load(path/'rtx2.npz') as b,np.load(path/'mlx.npz') as c:
        names=set('loss dlogits accum tied attn lse dq dk dv master m v weight'.split())
        for f,dev in [(a,'RTX 4090'),(b,'RTX 4090'),(c,'Apple')]:
            if str(f['input_sha'])!=sha or dev not in str(f['device']) or set(f.files)!=names|{'input_sha','device'}:raise ValueError('invalid capture')
        return {'input_sha256':sha,'devices':[str(f['device']) for f in (a,c)],'rtx1_vs_mlx':{k:diff(a[k],c[k]) for k in sorted(names)},'rtx1_vs_rtx2':{k:diff(a[k],b[k]) for k in sorted(names)}}


if __name__=='__main__': print(json.dumps(compare(Path(sys.argv[1])),indent=2))
