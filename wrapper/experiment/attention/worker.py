"""Fixture GQA: contiguous BS-head-D inputs, B-head-S logsumexp."""
import mlx.core as mx


def warp_dot(x, y):
    v = x * y
    for n in (32, 16, 8, 4, 2, 1):
        v = v[..., :n] + v[..., n:2*n]
    return v[..., 0]


def attention(q, k, v, scale, backward=None, fault=None):
    b, s, h, d = q.shape
    kv = k.shape[2]
    group = h // kv
    idx = mx.arange(h) % kv if fault == 'mapping' else mx.arange(h) // group
    k, v = k[:, :, idx, :], v[:, :, idx, :]
    q = q.transpose(0, 2, 1, 3)  # B,H,S,D
    if backward is not None:
        dy, lse, dk0, dv0 = backward
        dy = dy.transpose(0, 2, 1, 3)
        dp, prob = [], []
    else:
        m, denom, acc = mx.full(q.shape[:-1], -1e30), mx.zeros(q.shape[:-1]), mx.zeros(q.shape)
    for j in range(s):
        key, val = k[:, j, :, None, :], v[:, j, :, None, :]
        score = warp_dot(q, key) * scale
        allowed = mx.arange(s) >= (0 if fault == 'mask' else j)
        if backward is None:
            new = mx.where(allowed, mx.maximum(m, score), m)
            corr = mx.exp(m-new)
            p = mx.exp(mx.where(allowed, score-new, -float('inf')))
            m, denom, acc = new, denom*corr+p, acc*corr[..., None]+p[..., None]*val
        else:
            prob.append(mx.exp(mx.where(allowed, score-lse, -float('inf'))))
            dp.append(warp_dot(dy, val))
    if backward is None:
        out = (acc * (1/denom)[..., None]).transpose(0, 2, 1, 3)
        return out.astype(mx.float16), m+mx.log(denom)
    total = sum(p*x for p, x in zip(prob, dp))
    dq = mx.zeros(q.shape)
    dk, dv = [], []
    def gather(x):
        per_head = mx.sum(x, axis=2).reshape(b, kv, group, d)
        return per_head[:, :, 0] if fault == 'drop' else mx.sum(per_head, axis=2)
    for j, (p, x) in enumerate(zip(prob, dp)):
        ds = (p*(x-total)*scale)[..., None]
        dq = dq + ds*k[:, j, :, None, :]
        dk.append(gather(ds*q)); dv.append(gather(p[..., None]*dy))
    return dq.transpose(0, 2, 1, 3), dk0+mx.stack(dk, axis=1), dv0+mx.stack(dv, axis=1)
