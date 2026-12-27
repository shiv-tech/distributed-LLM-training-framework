from dataclasses import replace

import pytest
import torch
from distributed_utils import launch

from titantrain.config import ModelConfig, ParallelConfig
from titantrain.model import Transformer
from titantrain.parallel.comm import hierarchical_all_reduce, ring_all_reduce, tree_all_reduce
from titantrain.parallel.tensor import (
    ParallelCrossEntropy,
    VocabParallelEmbedding,
    full_weights,
    gather,
    load_full_weights,
    shard_axis,
    split,
    sync_replicas,
)

pytestmark = pytest.mark.distributed


def _check_tp(mesh):
    g = mesh.tp
    lookup = VocabParallelEmbedding(48, 8, g)
    criterion = ParallelCrossEntropy(g, ignore_index=-23)
    for bad in (-1, 48):
        with pytest.raises(IndexError, match="global vocabulary"):
            lookup(torch.tensor([bad]))
        with pytest.raises(IndexError, match="global vocabulary"):
            criterion(torch.ones(1, 24), torch.tensor([bad]))
    ignored = torch.randn(3, 24, requires_grad=True)
    loss = criterion(ignored, torch.full((3,), -23))
    loss.sum().backward()
    assert not loss.any() and not ignored.grad.any()
    for sequence, kv in [(False, 4), (True, 2), (True, 1), (False, 1)]:
        cfg = ModelConfig(
            48,
            8,
            32,
            2,
            4,
            kv,
            56,
            bias=True,
            position="rope" if kv > 1 else "learned",
            norm="layer" if kv == 1 else "rms",
            tie_embeddings=kv != 2,
        )
        ref = Transformer(cfg, seed=13)
        model = Transformer(cfg, group=g, sequence=sequence, seed=13)
        for name, value in full_weights(model, g).items():
            torch.testing.assert_close(value, ref.state_dict()[name])
        if sequence:
            ref = Transformer(cfg, seed=123)
            load_full_weights(model, ref.state_dict(), g)
        x = torch.arange(24).view(3, 8) * 7 % 48
        y = (x + 2) % 48
        y[1, 5:] = -100
        torch.testing.assert_close(gather(model(x), g), ref(x), atol=3e-6, rtol=1e-5)
        a, b = model.loss(x, y), ref.loss(x, y)
        torch.testing.assert_close(a, b)
        a.backward()
        b.backward()
        sync_replicas(model, g)
        grads = dict(ref.named_parameters())
        for name, p in model.named_parameters():
            expected = grads[name].grad
            if shard_axis(p) is not None:
                expected = split(expected, g, shard_axis(p))
            torch.testing.assert_close(
                p.grad, expected, atol=3e-6, rtol=3e-5, msg=lambda msg, name=name: f"{name}: {msg}"
            )


def _check_comm(mesh):
    with pytest.raises(ValueError, match="workers disagree"):
        mesh.agree("test configuration", {"different": mesh.rank})
    g = mesh.world
    n, i = g.size, g.index
    x = torch.arange(7, dtype=torch.float32) + i
    total = x.new_tensor(range(7)) * n + n * (n - 1) / 2
    torch.testing.assert_close(g.all_reduce(x.clone()), total)
    for fn in (ring_all_reduce, tree_all_reduce):
        torch.testing.assert_close(fn(x, g), total)
        torch.testing.assert_close(fn(x[:1], g), total[:1])
    for host_size in (1, n):
        local, leaders = mesh.hierarchy(host_size)
        torch.testing.assert_close(hierarchical_all_reduce(x, local, leaders), total)
    values = [torch.arange(7, dtype=torch.float32) + j for j in range(n)]
    out = g.gather(x)
    if i == 0:
        assert all(torch.equal(a, b) for a, b in zip(out, values, strict=True))
    torch.testing.assert_close(g.scatter(torch.empty_like(x), values if i == 0 else None), x)
    torch.testing.assert_close(g.broadcast(x.clone(), n - 1), values[-1])
    torch.testing.assert_close(g.all_to_all(x.repeat(n, 1)), torch.stack(values))
    torch.testing.assert_close(g.all_gather(x[None, :]), torch.stack(values))
    torch.testing.assert_close(g.reduce_scatter(x.repeat(n, 1)), total[None, :])
    assert g.payload and g.calls
    with pytest.raises(RuntimeError, match="mismatch"):
        if i == 0:
            g.all_reduce(x)
        else:
            g.broadcast(x)


def test_tensor_parallel(tmp_path):
    launch(tmp_path, ParallelConfig(tp=2, timeout_s=45), _check_tp)


def test_communication(tmp_path):
    launch(
        tmp_path,
        replace(ParallelConfig(), dp=3, timeout_s=45, validate_collectives=True),
        _check_comm,
    )
