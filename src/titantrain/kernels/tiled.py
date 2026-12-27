"""Streaming softmax attention. Save per-row log normalizers, never a score matrix."""

import torch
import triton
import triton.language as tl


@triton.jit
def _valid(i, j, N, CAUSAL: tl.constexpr, WINDOW: tl.constexpr):
    ok = (i[:, None] < N) & (j[None, :] < N)
    if CAUSAL:
        dist = i[:, None] - j[None, :]
        ok = ok & (dist >= 0)
        if WINDOW:
            ok = ok & (dist < WINDOW)
    return ok


@triton.jit
def _forward(
    Q,
    K,
    V,
    Out,
    LSE,
    N,
    H,
    Hkv,
    D,
    SCALE,
    CAUSAL: tl.constexpr,
    WINDOW: tl.constexpr,
    TILE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    bh = tl.program_id(1)
    kv = (bh // H) * Hkv + (bh % H) // (H // Hkv)
    start = tl.program_id(0) * TILE
    i = start + tl.arange(0, TILE)
    d = tl.arange(0, WIDTH)
    qo = (bh * N + i[:, None]) * D + d[None, :]
    qmask = (i[:, None] < N) & (d[None, :] < D)
    q = tl.load(Q + qo, qmask, 0.0)
    maximum = tl.full((TILE,), -1e30, tl.float32)
    mass = tl.zeros((TILE,), tl.float32)
    acc = tl.zeros((TILE, WIDTH), tl.float32)
    lo = 0
    hi = N
    if CAUSAL:
        hi = tl.minimum(start + TILE, N)
        if WINDOW:
            lo = tl.maximum(0, start - WINDOW + 1)
    for key in range(lo, hi, TILE):
        j = key + tl.arange(0, TILE)
        ko = (kv * N + j[:, None]) * D + d[None, :]
        mask = (j[:, None] < N) & (d[None, :] < D)
        k = tl.load(K + ko, mask, 0.0)
        v = tl.load(V + ko, mask, 0.0)
        score = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
        ok = _valid(i, j, N, CAUSAL, WINDOW)
        score = tl.where(ok, score, -1e30)
        new_max = tl.maximum(maximum, tl.max(score, 1))
        a = tl.exp(maximum - new_max)
        p = tl.where(ok, tl.exp(score - new_max[:, None]), 0.0)
        mass = a * mass + tl.sum(p, 1)
        acc = acc * a[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        maximum = new_max
    # Masked tail rows have no keys. Keep their arithmetic finite before the masked stores.
    mass = tl.where(i < N, mass, 1.0)
    tl.store(Out + qo, acc / mass[:, None], qmask)
    tl.store(LSE + bh * N + i, maximum + tl.log(mass), i < N)


@triton.jit
def _grad_q(
    Q,
    K,
    V,
    G,
    DQ,
    LSE,
    Delta,
    N,
    H,
    Hkv,
    D,
    SCALE,
    CAUSAL: tl.constexpr,
    WINDOW: tl.constexpr,
    TILE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    bh = tl.program_id(1)
    kv = (bh // H) * Hkv + (bh % H) // (H // Hkv)
    start = tl.program_id(0) * TILE
    i = start + tl.arange(0, TILE)
    d = tl.arange(0, WIDTH)
    qo = (bh * N + i[:, None]) * D + d[None, :]
    qmask = (i[:, None] < N) & (d[None, :] < D)
    q = tl.load(Q + qo, qmask, 0.0)
    g = tl.load(G + qo, qmask, 0.0)
    lse = tl.load(LSE + bh * N + i, i < N, 0.0)
    delta = tl.load(Delta + bh * N + i, i < N, 0.0)
    dq = tl.zeros((TILE, WIDTH), tl.float32)
    lo = 0
    hi = N
    if CAUSAL:
        hi = tl.minimum(N, start + TILE)
        if WINDOW:
            lo = tl.maximum(0, start - WINDOW + 1)
    for key in range(lo, hi, TILE):
        j = key + tl.arange(0, TILE)
        ko = (kv * N + j[:, None]) * D + d[None, :]
        mask = (j[:, None] < N) & (d[None, :] < D)
        k = tl.load(K + ko, mask, 0.0)
        v = tl.load(V + ko, mask, 0.0)
        z = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
        p = tl.exp(tl.where(_valid(i, j, N, CAUSAL, WINDOW), z - lse[:, None], -1e30))
        dp = tl.dot(g, tl.trans(v), input_precision="ieee")
        ds = p * (dp - delta[:, None]) * SCALE
        dq += tl.dot(ds.to(k.dtype), k, input_precision="ieee")
    tl.store(DQ + qo, dq, qmask)


@triton.jit
def _grad_kv(
    Q,
    K,
    V,
    G,
    DK,
    DV,
    LSE,
    Delta,
    N,
    D,
    GROUP,
    SCALE,
    CAUSAL: tl.constexpr,
    WINDOW: tl.constexpr,
    TILE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    kv = tl.program_id(1)
    start = tl.program_id(0) * TILE
    j = start + tl.arange(0, TILE)
    d = tl.arange(0, WIDTH)
    ko = (kv * N + j[:, None]) * D + d[None, :]
    kmask = (j[:, None] < N) & (d[None, :] < D)
    k = tl.load(K + ko, kmask, 0.0)
    v = tl.load(V + ko, kmask, 0.0)
    dk = tl.zeros((TILE, WIDTH), tl.float32)
    dv = tl.zeros((TILE, WIDTH), tl.float32)
    lo = 0
    hi = N
    if CAUSAL:
        lo = start
        if WINDOW:
            hi = tl.minimum(N, start + TILE + WINDOW - 1)
    # One program owns a key tile across all its query heads, so dK/dV need no atomics.
    for head in range(0, GROUP):
        bh = kv * GROUP + head
        for query in range(lo, hi, TILE):
            i = query + tl.arange(0, TILE)
            qo = (bh * N + i[:, None]) * D + d[None, :]
            mask = (i[:, None] < N) & (d[None, :] < D)
            q = tl.load(Q + qo, mask, 0.0)
            g = tl.load(G + qo, mask, 0.0)
            lse = tl.load(LSE + bh * N + i, i < N, 0.0)
            delta = tl.load(Delta + bh * N + i, i < N, 0.0)
            z = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
            p = tl.exp(tl.where(_valid(i, j, N, CAUSAL, WINDOW), z - lse[:, None], -1e30))
            dv += tl.dot(tl.trans(p).to(g.dtype), g, input_precision="ieee")
            dp = tl.dot(g, tl.trans(v), input_precision="ieee")
            ds = p * (dp - delta[:, None]) * SCALE
            dk += tl.dot(tl.trans(ds).to(q.dtype), q, input_precision="ieee")
    tl.store(DK + ko, dk, kmask)
    tl.store(DV + ko, dv, kmask)


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window, causal):
        b, h, n, d = q.shape
        hkv = k.size(1)
        tile = 16 if d > 64 else 32
        width = max(16, triton.next_power_of_2(d))
        out = torch.empty_like(q)
        lse = torch.empty((b, h, n), device=q.device, dtype=torch.float32)
        _forward[(triton.cdiv(n, tile), b * h)](
            q,
            k,
            v,
            out,
            lse,
            n,
            h,
            hkv,
            d,
            d**-0.5,
            causal,
            window,
            tile,
            width,
            num_warps=4,
            num_stages=1,
        )
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.args = (causal, window, tile, width)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse = ctx.saved_tensors
        b, h, n, d = q.shape
        hkv = k.size(1)
        causal, window, tile, width = ctx.args
        grad = grad.contiguous()
        delta = (grad.float() * out.float()).sum(-1)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _grad_q[(triton.cdiv(n, tile), b * h)](
            q,
            k,
            v,
            grad,
            dq,
            lse,
            delta,
            n,
            h,
            hkv,
            d,
            d**-0.5,
            causal,
            window,
            tile,
            width,
            num_warps=4,
            num_stages=1,
        )
        _grad_kv[(triton.cdiv(n, tile), b * hkv)](
            q,
            k,
            v,
            grad,
            dk,
            dv,
            lse,
            delta,
            n,
            d,
            h // hkv,
            d**-0.5,
            causal,
            window,
            tile,
            width,
            num_warps=4,
            num_stages=1,
        )
        return dq, dk, dv, None, None


def attention(q, k, v, window=0, causal=True):
    if (
        q.ndim != 4
        or k.ndim != 4
        or k.shape != v.shape
        or q.size(0) != k.size(0)
        or q.shape[2:] != k.shape[2:]
        or q.size(1) % k.size(1)
        or q.size(-1) > 128
        or q.dtype != k.dtype
        or k.dtype != v.dtype
        or window < 0
    ):
        raise ValueError(
            "attention requires [B,H,S,D<=128], matching B,S,D,dtype and Hq divisible by Hkv"
        )
    return _Attention.apply(q, k, v, window, causal)
