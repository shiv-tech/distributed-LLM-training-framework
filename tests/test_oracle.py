"""An independent dense decoder and update check using only PyTorch math on copied weights."""

import math

import pytest
import torch
import torch.nn.functional as F

from titantrain.config import Config, ModelConfig, TrainConfig
from titantrain.data.loader import Batch
from titantrain.model import Transformer
from titantrain.parallel.topology import Mesh
from titantrain.trainer import Trainer


def plain_decoder(cfg, parameters, tokens):
    """No TitanTrain forward functions, cached trig tables, masks or attention primitives."""
    pos = torch.arange(tokens.size(1))
    h, kv, d = cfg.heads, cfg.kv_heads, cfg.dim // cfg.heads
    distance = pos[:, None] - pos[None, :]
    allowed = distance >= 0
    if cfg.window:
        allowed &= distance < cfg.window

    def rotate(x):
        if cfg.position != "rope":
            return x
        frequencies = cfg.rope_theta ** (-torch.arange(d // 2, dtype=x.dtype) / (d // 2))
        angles = pos[:, None] * frequencies
        phases = torch.polar(torch.ones_like(angles), angles)
        pairs = torch.view_as_complex(x.unflatten(-1, (d // 2, 2)))
        return torch.view_as_real(pairs * phases[:, None, :]).flatten(-2)

    def norm(x, key):
        weight = parameters[key + ".weight"]
        if cfg.norm == "layer":
            return F.layer_norm(x, (cfg.dim,), weight, parameters[key + ".bias"], cfg.eps)
        return F.rms_norm(x, (cfg.dim,), weight, cfg.eps)

    def linear(x, key):
        return F.linear(x, parameters[key + ".weight"], parameters.get(key + ".bias"))

    table = parameters["embedding.tokens.weight"]
    x = table[tokens]
    if cfg.position == "learned":
        x = x + parameters["embedding.positions.weight"][pos]
    for i in range(cfg.layers):
        block = f"blocks.{i}."
        y = norm(x, block + "pre_attention")
        attn = block + "attention."
        q = rotate(linear(y, attn + "q").unflatten(-1, (h, d)))
        k = rotate(linear(y, attn + "k").unflatten(-1, (kv, d)))
        v = linear(y, attn + "v").unflatten(-1, (kv, d))
        k, v = k.repeat_interleave(h // kv, dim=2), v.repeat_interleave(h // kv, dim=2)
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(d)
        probability = torch.softmax(scores.masked_fill(~allowed, -torch.inf), dim=-1)
        z = torch.einsum("bhqk,bkhd->bqhd", probability, v)
        x = x + linear(z.flatten(-2), attn + "out")
        y = norm(x, block + "pre_mlp")
        ffn = block + "mlp."
        up = linear(y, ffn + "up")
        if cfg.activation == "gelu":
            hidden = up * (1 + torch.erf(up / math.sqrt(2))) / 2
        else:
            gate = linear(y, ffn + "gate")
            hidden = up * gate * gate.sigmoid()
        x = x + linear(hidden, ffn + "down")
    head = table if cfg.tie_embeddings else parameters["output.head.weight"]
    return F.linear(norm(x, "output.norm"), head)


def examples(cfg, seed):
    rng = torch.Generator().manual_seed(seed)
    docs = torch.randint(cfg.vocab_size, (5, 8), generator=rng)
    labels = docs[:, 1:].clone()
    labels[0, 2:] = -100
    labels[2, :] = -100
    labels[3, :3] = -100
    return docs[:, :-1], labels


@pytest.mark.parametrize(
    ("kv", "window", "learned", "tied"),
    [(1, 3, False, True), (2, 0, False, False), (4, 4, True, True)],
)
def test_forward_and_every_gradient_against_float64(kv, window, learned, tied):
    cfg = ModelConfig(
        43,
        11,
        24,
        2,
        4,
        kv,
        37,
        window=window,
        bias=True,
        tie_embeddings=tied,
        norm="layer" if learned else "rms",
        position="learned" if learned else "rope",
        activation="gelu" if learned else "swiglu",
        rope_theta=127.0,
    )
    model = Transformer(cfg)
    weights = {k: p.detach().double().requires_grad_() for k, p in model.named_parameters()}
    x, y = examples(cfg, 31)
    reference = plain_decoder(cfg, weights, x)
    expected = F.cross_entropy(reference.transpose(1, 2), y)
    expected.backward()
    observed = model.loss(x, y)
    observed.backward()
    torch.testing.assert_close(model(x), reference.float(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(observed, expected.float(), rtol=2e-6, atol=1e-6)
    for key, param in model.named_parameters():
        assert param.grad is not None and weights[key].grad is not None
        torch.testing.assert_close(
            param.grad,
            weights[key].grad.float(),
            rtol=1e-4,
            atol=5e-7,
            msg=lambda s, key=key: f"{key}: {s}",
        )


def test_accumulated_clipped_updates_against_flat_global_batch():
    train = TrainConfig(
        steps=3,
        device="cpu",
        global_batch=5,
        micro_batch=2,
        clip=0.2,
        recompute=1,
        decay="constant",
        lr=0.0004,
        weight_decay=0.07,
    )
    model = ModelConfig(43, 7, 24, 2, 4, 2, 37, window=4)
    runner = Trainer(Config(model=model, train=train), Mesh())
    params = dict(runner.stages["0"].named_parameters())
    ref = {name: p.detach().clone().requires_grad_() for name, p in params.items()}
    adam = torch.optim.AdamW(list(ref.values()), lr=train.lr, weight_decay=train.weight_decay)
    try:
        for step in range(train.steps):
            x, y = examples(model, step)
            adam.zero_grad()
            loss = F.cross_entropy(plain_decoder(model, ref, x).transpose(1, 2), y)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(list(ref.values()), train.clip)
            assert norm.item() > train.clip
            adam.step()

            # The engine receives an extra padding row to equalize microbatch shapes.
            padded_x = F.pad(x, (0, 0, 0, 1))
            padded_y = F.pad(y, (0, 0, 0, 1), value=-100)
            pieces = list(zip(padded_x.split(2), padded_y.split(2), strict=True))
            result = runner.step(Batch(pieces, 5, list(range(5))))
            assert result["valid_tokens"] == int((y != -100).sum())
            assert result["loss"] == pytest.approx(loss.item(), abs=1e-6)
            assert result["grad_norm"] == pytest.approx(norm.item(), abs=2e-6)
            torch.testing.assert_close(params, ref, rtol=2e-4, atol=3e-6)
    finally:
        runner.close()
