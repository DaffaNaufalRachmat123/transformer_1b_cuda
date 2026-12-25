"""Verify the seven FP16 scalars uniquely identified by the historical RTX log."""
import base64
import hashlib
import io
import re
import sys
import tarfile
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_mlx as bridge


def main():
    log = bridge.FIXTURE.with_suffix('.txt').read_bytes()
    if (hashlib.sha256(log).hexdigest() != '7ad7c5171a35e560288f3070aec8f2fe96dd88c94db767a4093102d24377cb10'
            or hashlib.sha256(bridge.FIXTURE.read_bytes()).hexdigest() != bridge.DIGEST):
        raise ValueError('historical evidence hash mismatch')
    rows = re.findall(rb'D=(\d+)\s+summed\s+\d+ /\s*\d+\s+dims\s+rsqrt=(\S+)\s+PASS', log)
    expected = {}
    values = np.arange(65536, dtype='<u2').view('<f2')
    for d, text in rows:
        bits = [i for i, x in enumerate(values) if np.isfinite(x) and format(float(x), '.5f') == text.decode()]
        if len(bits) != 1: raise ValueError('ambiguous printed half')
        expected[int(d)] = bits[0].to_bytes(2,'little')
    if set(expected) != {64,128,256,512,768,1024,3072}: raise ValueError('incomplete log')

    seen = {}
    original = bridge.dispatch
    def capture(header, reader, bad):
        op,b,s,h,d,eps = bridge.HEADER.unpack(header)
        op, result = original(header, reader, bad)
        if op == 0 and eps == 0 and b*s == 4:
            # Response order from the actual worker: O, saved rsqrt, saved norm.
            seen[d] = result[b*s*d*2:b*s*d*2+2]
        return op, result
    if not mx.metal.is_available(): raise RuntimeError('Metal GPU required')
    mx.set_default_device(mx.gpu)
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload,mode='w:gz') as t:
        for f in (bridge.FIXTURE, *(bridge.HERE/n for n in ('cpu.c','exports.map','mlx_bridge.h'))):
            t.add(f,arcname=f.name)
    bridge.dispatch = capture
    try:
        bridge.run(base64.b64encode(payload.getvalue()), False)
    finally:
        bridge.dispatch = original
    if seen != expected: raise ValueError(f'bit mismatch: {seen} vs {expected}')
    print('RTX (unique from FP16 print) == MLX (raw), little-endian bytes per D:',
          {k:v.hex() for k,v in seen.items()})


if __name__ == '__main__': main()
