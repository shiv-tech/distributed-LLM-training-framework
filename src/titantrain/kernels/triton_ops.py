"""CUDA kernels written in Triton. Imported only when explicitly requested."""

import math

import torch
import triton
import triton.language as tl

from .tiled import attention

POINTS = ("add", "mul", "relu", "gelu", "silu", "swiglu", "bias_gelu", "dropout", "causal_mask")
BLOCK = 256


@triton.jit
def _point(
    X,
    Y,
    G,
    Out,
    Other,
    n,
    width,
    OP: tl.constexpr,
    REVERSE: tl.constexpr,
    P: tl.constexpr,
    WINDOW: tl.constexpr,
    ROWS: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < n
    a = tl.load(X + i, mask, 0.0).to(tl.float32)
    if OP == 0 or OP == 1 or OP == 5 or OP == 7:
        b = tl.load(Y + i, mask, 0.0).to(tl.float32)
    if REVERSE:
        grad = tl.load(G + i, mask, 0.0).to(tl.float32)
    if OP == 0:
        if REVERSE:
            out = grad
        else:
            out = a + b
    elif OP == 1:
        if REVERSE:
            out = grad * b
            tl.store(Other + i, grad * a, mask)
        else:
            out = a * b
    elif OP == 2:
        if REVERSE:
            out = tl.where(a > 0, grad, 0.0)
        else:
            out = tl.maximum(a, 0.0)
    elif OP == 3 or OP == 6:
        if OP == 6:
            a += tl.load(Y + i % width, mask, 0.0).to(tl.float32)
        cdf = 0.5 * (1.0 + tl.erf(a * 0.7071067811865476))
        if REVERSE:
            out = grad * (cdf + a * 0.3989422804014327 * tl.exp(-0.5 * a * a))
        else:
            out = a * cdf
    elif OP == 4 or OP == 5:
        sig = tl.sigmoid(a)
        if REVERSE:
            out = grad * sig * (1.0 + a * (1.0 - sig))
            if OP == 5:
                tl.store(Other + i, grad * a * sig, mask)
                out *= b
        else:
            out = a * sig
            if OP == 5:
                out *= b
    elif OP == 7:
        if REVERSE:
            out = grad * b / (1.0 - P)
        else:
            out = a * b / (1.0 - P)
    else:
        distance = (i // width) % ROWS - i % width
        valid = distance >= 0
        if WINDOW > 0:
            valid = valid & (distance < WINDOW)
        if REVERSE:
            out = tl.where(valid, grad, 0.0)
        else:
            out = tl.where(valid, a, -float("inf"))
    tl.store(Out + i, out, mask)


class _Point(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, op, p, window):
        n, width = x.numel(), x.size(-1)
        rows = x.size(-2) if op == 8 else 1
        out = torch.empty_like(x)
        _point[(triton.cdiv(n, BLOCK),)](
            x, y, x, out, out, n, width, op, False, p, window, rows, BLOCK
        )
        ctx.save_for_backward(x, y)
        ctx.args = (op, p, window, rows)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, y = ctx.saved_tensors
        op, p, window, rows = ctx.args
        dx = torch.empty_like(x)
        dy = torch.empty_like(y) if op in (1, 5) else None
        _point[(triton.cdiv(x.numel(), BLOCK),)](
            x, y, grad.contiguous(), dx, dy, x.numel(), x.size(-1), op, True, p, window, rows, BLOCK
        )
        if op == 0:
            dy = grad
        elif op == 6:
            dy = dx.reshape(-1, x.size(-1)).sum(0)
        return dx, dy, None, None, None


@triton.jit
def _rotate(X, C, S, Y, n, period, REVERSE: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < n
    x = tl.load(X + 2 * i, mask, 0.0).to(tl.float32)
    y = tl.load(X + 2 * i + 1, mask, 0.0).to(tl.float32)
    c = tl.load(C + i % period, mask, 0.0).to(tl.float32)
    s = tl.load(S + i % period, mask, 0.0).to(tl.float32)
    if REVERSE:
        s = -s
    tl.store(Y + 2 * i, x * c - y * s, mask)
    tl.store(Y + 2 * i + 1, y * c + x * s, mask)


def _rotation(x, c, s, reverse):
    out = torch.empty_like(x)
    n = x.numel() // 2
    _rotate[(triton.cdiv(n, BLOCK),)](x, c, s, out, n, c.numel(), reverse, BLOCK)
    return out


class _Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, s):
        ctx.save_for_backward(x, c, s)
        return _rotation(x, c, s, False)

    @staticmethod
    def backward(ctx, grad):
        x, c, s = ctx.saved_tensors
        dx = _rotation(grad.contiguous(), c, s, True)
        dc = ds = None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            a, b = x[..., ::2].float(), x[..., 1::2].float()
            ga, gb = grad[..., ::2].float(), grad[..., 1::2].float()
            dc = (ga * a + gb * b).sum_to_size(c.size()).to(c.dtype)
            ds = (gb * a - ga * b).sum_to_size(s.size()).to(s.dtype)
        return dx, dc, ds


@triton.jit
def _sum(X, Out, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    part = tl.load(X + i, i < n, 0.0).to(tl.float32)
    tl.store(Out + tl.program_id(0), tl.sum(part, 0))


class _Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.shape, ctx.dtype = x.shape, x.dtype
        while x.numel() > 1:
            n = triton.cdiv(x.numel(), 1024)
            out = torch.empty(n, device=x.device, dtype=torch.float32)
            _sum[(n,)](x, out, x.numel(), 1024)
            x = out
        return x.float().reshape(())

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.dtype).expand(ctx.shape)


@triton.jit
def _soft(
    X,
    Y,
    Out,
    G,
    N,
    MODE: tl.constexpr,
    REVERSE: tl.constexpr,
    IGNORE: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    offsets = row * N + j
    mask = j < N
    x = tl.load(X + offsets, mask, -float("inf")).to(tl.float32)
    shifted = x - tl.max(x, 0)
    exp = tl.exp(shifted)
    denom = tl.sum(exp, 0)
    probs = exp / denom
    if MODE == 2:
        label = tl.load(Y + row)
        if REVERSE:
            g = tl.load(G + row).to(tl.float32)
            dx = tl.where(label == IGNORE, 0.0, g * (probs - (j == label).to(tl.float32)))
            tl.store(Out + offsets, dx, mask)
        else:
            correct = tl.sum(tl.where((j == label) & mask, shifted, 0.0), 0)
            tl.store(Out + row, tl.where(label == IGNORE, 0.0, tl.log(denom) - correct))
    elif REVERSE:
        grad = tl.load(G + offsets, mask, 0.0).to(tl.float32)
        if MODE == 0:
            y = probs * (grad - tl.sum(probs * grad, 0))
        else:
            y = grad - probs * tl.sum(grad, 0)
        tl.store(Out + offsets, y, mask)
    else:
        if MODE == 0:
            result = probs
        else:
            result = shifted - tl.log(denom)
        tl.store(Out + offsets, result, mask)


class _Soft(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, labels, mode, ignore):
        out = (
            torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
            if mode == 2
            else torch.empty_like(x)
        )
        ctx.save_for_backward(x, labels)
        ctx.mode, ctx.ignore = mode, ignore
        n = x.size(-1)
        _soft[(x.numel() // n,)](
            x, labels, out, x, n, mode, False, ignore, triton.next_power_of_2(n)
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        x, labels = ctx.saved_tensors
        dx = torch.empty_like(x)
        n = x.size(-1)
        _soft[(x.numel() // n,)](
            x,
            labels,
            dx,
            grad.contiguous(),
            n,
            ctx.mode,
            True,
            ctx.ignore,
            triton.next_power_of_2(n),
        )
        return dx, None, None, None


@triton.jit
def _norm(
    X,
    R,
    W,
    Bias,
    Out,
    Mean,
    Rstd,
    N,
    EPS: tl.constexpr,
    LAYER: tl.constexpr,
    ADD: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    mask = j < N
    idx = row * N + j
    x = tl.load(X + idx, mask, 0.0).to(tl.float32)
    if ADD:
        x += tl.load(R + idx, mask, 0.0).to(tl.float32)
    if LAYER:
        mu = tl.sum(x, 0) / N
        x = tl.where(mask, x - mu, 0.0)
        tl.store(Mean + row, mu)
    rs = tl.rsqrt(tl.sum(x * x, 0) / N + EPS)
    tl.store(Rstd + row, rs)
    y = x * rs * tl.load(W + j, mask, 0.0).to(tl.float32)
    if LAYER:
        y += tl.load(Bias + j, mask, 0.0).to(tl.float32)
    tl.store(Out + idx, y, mask)


@triton.jit
def _norm_grad(
    X, R, W, G, DX, Mean, Rstd, N, LAYER: tl.constexpr, ADD: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0)
    j = tl.arange(0, B)
    mask = j < N
    idx = row * N + j
    x = tl.load(X + idx, mask, 0.0).to(tl.float32)
    if ADD:
        x += tl.load(R + idx, mask, 0.0).to(tl.float32)
    if LAYER:
        x = tl.where(mask, x - tl.load(Mean + row), 0.0)
    rs = tl.load(Rstd + row)
    hat = x * rs
    grad = tl.load(G + idx, mask, 0.0).to(tl.float32)
    z = grad * tl.load(W + j, mask, 0.0).to(tl.float32)
    dx = z - hat * tl.sum(hat * z, 0) / N
    if LAYER:
        dx -= tl.sum(z, 0) / N
    tl.store(DX + idx, dx * rs, mask)


@triton.jit
def _norm_weights(
    X,
    R,
    G,
    DW,
    DB,
    Mean,
    Rstd,
    M,
    N,
    LAYER: tl.constexpr,
    ADD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    j = tl.program_id(0) * BN + tl.arange(0, BN)
    dw = tl.zeros((BM, BN), tl.float32)
    db = tl.zeros((BM, BN), tl.float32)
    for base in range(0, M, BM):
        i = base + tl.arange(0, BM)
        idx = i[:, None] * N + j[None, :]
        valid = (i[:, None] < M) & (j[None, :] < N)
        x = tl.load(X + idx, valid, 0.0).to(tl.float32)
        if ADD:
            x += tl.load(R + idx, valid, 0.0).to(tl.float32)
        g = tl.load(G + idx, valid, 0.0).to(tl.float32)
        rs = tl.load(Rstd + i, i < M, 0.0)
        if LAYER:
            x -= tl.load(Mean + i, i < M, 0.0)[:, None]
            db += g
        dw += g * x * rs[:, None]
    tl.store(DW + j, tl.sum(dw, 0), j < N)
    if LAYER:
        tl.store(DB + j, tl.sum(db, 0), j < N)


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, residual, eps):
        n = x.size(-1)
        rows = x.numel() // n
        out = torch.empty_like(x)
        mean = torch.empty(rows, device=x.device, dtype=torch.float32)
        rs = torch.empty_like(mean)
        _norm[(rows,)](
            x,
            residual,
            w,
            bias,
            out,
            mean,
            rs,
            n,
            eps,
            bias is not None,
            residual is not None,
            triton.next_power_of_2(n),
        )
        ctx.save_for_backward(x, w, bias, residual, mean, rs)
        return out

    @staticmethod
    def backward(ctx, grad):
        x, w, bias, residual, mean, rs = ctx.saved_tensors
        n = x.size(-1)
        rows = x.numel() // n
        grad = grad.contiguous()
        dx, dw = torch.empty_like(x), torch.empty_like(w)
        db = torch.empty_like(bias) if bias is not None else None
        layer, add = bias is not None, residual is not None
        _norm_grad[(rows,)](
            x, residual, w, grad, dx, mean, rs, n, layer, add, triton.next_power_of_2(n)
        )
        _norm_weights[(triton.cdiv(n, 64),)](
            x, residual, grad, dw, db, mean, rs, rows, n, layer, add, 16, 64
        )
        return dx, dw, db, dx if add else None, None


@triton.jit
def _transpose(X, Y, M, N, B: tl.constexpr):
    b = tl.program_id(2)
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.program_id(1) * B + tl.arange(0, B)
    vals = tl.load(
        X + b * M * N + i[:, None] * N + j[None, :], (i[:, None] < M) & (j[None, :] < N), 0.0
    )
    tl.store(
        Y + b * M * N + j[:, None] * M + i[None, :],
        tl.trans(vals),
        (i[None, :] < M) & (j[:, None] < N),
    )


def _trans(x):
    m, n = x.shape[-2:]
    out = torch.empty((*x.shape[:-2], n, m), device=x.device, dtype=x.dtype)
    _transpose[(triton.cdiv(m, 32), triton.cdiv(n, 32), x.numel() // (m * n))](x, out, m, n, 32)
    return out


class _Transpose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return _trans(x)

    @staticmethod
    def backward(ctx, grad):
        return _trans(grad.contiguous())


@triton.jit
def _mm(A, B, C, M, N, K, AM, AK, BK, BN, BM: tl.constexpr, BW: tl.constexpr, DEPTH: tl.constexpr):
    batch = tl.program_id(2)
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BW + tl.arange(0, BW)
    acc = tl.zeros((BM, BW), tl.float32)
    for k0 in range(0, K, DEPTH):
        k = k0 + tl.arange(0, DEPTH)
        a = tl.load(
            A + batch * M * K + i[:, None] * AM + k[None, :] * AK,
            (i[:, None] < M) & (k[None, :] < K),
            0.0,
        )
        b = tl.load(
            B + batch * K * N + k[:, None] * BK + j[None, :] * BN,
            (k[:, None] < K) & (j[None, :] < N),
            0.0,
        )
        acc = tl.dot(a, b, acc, input_precision="ieee")
    tl.store(
        C + batch * M * N + i[:, None] * N + j[None, :], acc, (i[:, None] < M) & (j[None, :] < N)
    )


def _gemm(a, b):
    m, k = a.shape[-2:]
    n = b.size(-1)
    c = a.new_empty((*a.shape[:-1], n))
    _mm[(triton.cdiv(m, 32), triton.cdiv(n, 32), a.numel() // (m * k))](
        a, b, c, m, n, k, a.stride(-2), a.stride(-1), b.stride(-2), b.stride(-1), 32, 32, 32
    )
    return c


class _Gemm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return _gemm(a, b)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        g = grad.contiguous()
        return _gemm(g, b.transpose(-1, -2)), _gemm(a.transpose(-1, -2), g)


@triton.jit
def _embedding(W, Indices, Y, V, N, SIZE, REVERSE: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    idx = tl.load(Indices + i // N, i < SIZE, 0)
    valid = (i < SIZE) & (idx >= 0) & (idx < V)
    offset = idx * N + i % N
    if REVERSE:
        g = tl.load(Y + i, valid, 0.0).to(tl.float32)
        tl.atomic_add(W + offset, g, valid)
    else:
        w = tl.load(W + offset, valid, 0.0)
        tl.store(Y + i, w, i < SIZE)


class _Embedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, ids):
        n = w.size(1)
        result = w.new_empty((*ids.shape, n))
        ctx.save_for_backward(ids)
        ctx.shape, ctx.dtype = w.shape, w.dtype
        _embedding[(triton.cdiv(result.numel(), BLOCK),)](
            w, ids, result, w.size(0), n, result.numel(), False, BLOCK
        )
        return result

    @staticmethod
    def backward(ctx, grad):
        (ids,) = ctx.saved_tensors
        dw = torch.zeros(ctx.shape, device=ids.device, dtype=torch.float32)
        _embedding[(triton.cdiv(grad.numel(), BLOCK),)](
            dw, ids, grad.contiguous(), ctx.shape[0], ctx.shape[1], grad.numel(), True, BLOCK
        )
        return dw.to(ctx.dtype), None


@triton.jit
def _adamw(W, G, M, V, n, lr, decay, b1, b2, c1, c2, eps, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    ok = i < n
    w = tl.load(W + i, ok, 0.0)
    g = tl.load(G + i, ok, 0.0)
    m = b1 * tl.load(M + i, ok, 0.0) + (1.0 - b1) * g
    v = b2 * tl.load(V + i, ok, 0.0) + (1.0 - b2) * g * g
    w = w * (1.0 - lr * decay) - lr * (m / c1) / (tl.sqrt(v / c2) + eps)
    tl.store(M + i, m, ok)
    tl.store(V + i, v, ok)
    tl.store(W + i, w, ok)


def adamw(w, g, m, v, step, lr, decay, b1, b2, eps):
    if w.numel():
        _adamw[(triton.cdiv(w.numel(), BLOCK),)](
            w, g, m, v, w.numel(), lr, decay, b1, b2, 1 - b1**step, 1 - b2**step, eps, BLOCK
        )


def dispatch(name, inputs, options):
    args = tuple(x.contiguous() for x in inputs)
    x = args[0]
    if x.dtype not in (torch.float16, torch.float32, torch.bfloat16) or any(
        t.numel() == 0 for t in args
    ):
        raise ValueError("Triton requires nonempty floating point activations")
    if x.ndim == 0:
        raise ValueError("at least one dimension required")
    n = x.size(-1)
    if name in POINTS:
        y = args[1] if len(args) > 1 else None
        if name in ("add", "mul", "swiglu", "dropout") and (y is None or y.shape != x.shape):
            raise ValueError("matching inputs required")
        if name == "bias_gelu" and (y is None or y.shape != (n,)):
            raise ValueError("bias must match final dimension")
        if name == "causal_mask" and x.ndim < 2:
            raise ValueError("mask needs a matrix")
        p = options.get("p", 0.5)
        if name == "dropout" and (y is None or y.dtype != torch.bool or not 0 <= p < 1):
            raise ValueError("expected a boolean dropout mask and p in [0,1)")
        return _Point.apply(x, y, POINTS.index(name), p, options.get("window", 0))
    if name == "rope":
        _, cos, sin = args
        if x.ndim < 2 or n % 2 or cos.shape != sin.shape or cos.shape != (x.size(-2), n // 2):
            raise ValueError("invalid rotary dimensions")
        return _Rotate.apply(x, cos, sin)
    if name == "sum":
        return _Sum.apply(x)
    if name == "transpose":
        if x.ndim < 2:
            raise ValueError("transpose requires rank >= 2")
        return _Transpose.apply(x)
    if name in ("matmul", "bmm"):
        _, y = args
        if (
            x.ndim != (2 if name == "matmul" else 3)
            or x.ndim != y.ndim
            or x.dtype != y.dtype
            or x.size(-1) != y.size(-2)
            or x.shape[:-2] != y.shape[:-2]
        ):
            raise ValueError("incompatible matrix shapes or types")
        return _Gemm.apply(x, y)
    if name == "embedding":
        _, ids = args
        if (
            x.ndim != 2
            or ids.dtype not in (torch.int32, torch.int64)
            or bool(((ids < 0) | (ids >= x.size(0))).any())
        ):
            raise ValueError("invalid embedding indices")
        return _Embedding.apply(x, ids)
    if name in {"mha", "gqa", "attention", "tiled_attention"}:
        return attention(*args, **options)
    if n > 65536:
        raise ValueError("row kernel width must not exceed 65536")
    if name in {"softmax", "log_softmax", "cross_entropy"}:
        mode = ("softmax", "log_softmax", "cross_entropy").index(name)
        labels = args[1] if mode == 2 else None
        ignore = options.get("ignore_index", -100)
        if mode == 2 and (
            labels is None
            or labels.shape != x.shape[:-1]
            or labels.dtype != torch.long
            or bool(((labels != ignore) & ((labels < 0) | (labels >= n))).any())
        ):
            raise ValueError("invalid labels")
        return _Soft.apply(x, labels, mode, ignore)
    if name in {"rms_norm", "layer_norm", "residual_rms"}:
        w = args[2] if name == "residual_rms" else args[1]
        b = args[2] if name == "layer_norm" else None
        residual = args[1] if name == "residual_rms" else None
        if (
            w.shape != (n,)
            or (b is not None and b.shape != (n,))
            or (residual is not None and residual.shape != x.shape)
        ):
            raise ValueError("invalid normalization shape")
        eps = options.get("eps", 1e-5)
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("positive epsilon required")
        return _Norm.apply(x, w, b, residual, eps)
    raise ValueError(f"unsupported kernel {name}")
