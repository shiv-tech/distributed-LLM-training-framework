from dataclasses import replace

import pytest
import torch
from distributed_utils import launch

from titantrain.config import ModelConfig, ParallelConfig
from titantrain.model import Transformer
from titantrain.optim.engine import Optimizer, update
from titantrain.optim.precision import LossScaler
from titantrain.optim.shard import ParameterShards, local_part
from titantrain.parallel.data import GradientReducer
from titantrain.parallel.topology import Mesh


@pytest.mark.parametrize(
    ("kind", "oracle"),
    [("sgd", torch.optim.SGD), ("adam", torch.optim.Adam), ("adamw", torch.optim.AdamW)],
)
def test_optimizer_math(kind, oracle):
    expected = torch.nn.Parameter(torch.randn(11, 7))
    optimizer = oracle([expected], lr=0.002, weight_decay=0.1)
    actual = expected.detach().clone()
    state = {}
    for i in range(1, 9):
        grad = torch.randn_like(expected)
        expected.grad = grad.clone()
        optimizer.step()
        update(actual, grad, state, kind=kind, step=i, lr=0.002, decay=0.1)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_scaler_and_clipping():
    s = LossScaler(4.0, True, interval=2)
    for _ in range(2):
        grad = torch.tensor([12.0, 16.0])
        assert s.unscale_and_clip([(grad, True)], Mesh(), 2.0) == (True, 5.0)
        torch.testing.assert_close(grad, torch.tensor([1.2, 1.6]))
    assert s.scale == 8
    assert not s.unscale_and_clip([(torch.tensor([torch.nan]), False)], Mesh(), 0)[0]
    assert s.scale == 4


def _zero(mesh):
    cfg = ModelConfig(33, 5, 12, 2, 3, 1, 25, norm="layer", bias=True)
    for stage in range(4):
        mesh.config = replace(
            mesh.config, zero=stage, optimizer_cpu=stage > 0, parameter_cpu=stage == 3
        )
        ref = Transformer(cfg)
        model = Transformer(cfg)
        if stage == 3:
            shards = ParameterShards(mesh)
            shards.attach(model)
            assert model.embedding.tokens.weight is model.output.head.weight
        opt = Optimizer(model, mesh)
        oracle = torch.optim.AdamW(ref.parameters(), lr=0.001, weight_decay=0.1)
        reducer = (
            GradientReducer(model, mesh.dp, "async", 0.001, average=False) if stage < 2 else None
        )
        for i in range(3):
            tokens = (torch.arange(35).reshape(7, 5) + i) % 33
            labels = (tokens + 1) % 33
            labels[1, 1:] = -100
            labels[-1, :] = -100
            opt.zero_grad()
            oracle.zero_grad()
            ref.loss(tokens, labels).backward()
            ref_norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), 0.3)
            oracle.step()
            x, y = tokens[mesh.rank :: mesh.dp.size], labels[mesh.rank :: mesh.dp.size]
            count = labels.ne(-100).sum()
            for j, (a, b) in enumerate(zip(x.chunk(2), y.chunk(2), strict=True)):
                if reducer and j == 1:
                    reducer.arm()
                loss = model.criterion(model(a), b).sum() / count
                loss.backward()
            if reducer:
                reducer.finish()
            grads = opt.prepare()
            finite, norm = LossScaler().unscale_and_clip(grads, mesh, 0.3)
            assert finite and norm == pytest.approx(ref_norm.item(), abs=2e-5)
            if stage == 2:
                assert all(p.grad is None for p in model.parameters())
            opt.step(0.001)
            for name, p in model.named_parameters():
                expected = ref.get_parameter(name).detach()
                if stage == 3:
                    expected = local_part(expected, mesh.dp, pad=True)
                torch.testing.assert_close(
                    p,
                    expected,
                    atol=2e-5,
                    rtol=1e-4,
                    msg=f"stage {stage}, step {i}, {name}, max error {(p - expected).abs().max()}",
                )
            reloaded = Optimizer(model, mesh)
            reloaded.load_state_dict(opt.state_dict())
            assert reloaded.steps == i + 1
            opt = reloaded
        if reducer:
            reducer.close()


def _stage_two_overlap(mesh):
    torch.manual_seed(9)
    model = torch.nn.Sequential(torch.nn.Linear(3, 7), torch.nn.Tanh(), torch.nn.Linear(7, 1))
    ref = torch.nn.Sequential(torch.nn.Linear(3, 7), torch.nn.Tanh(), torch.nn.Linear(7, 1))
    ref.load_state_dict(model.state_dict())
    oracle = torch.optim.AdamW(ref.parameters(), lr=0.002, weight_decay=0.1)
    opt = Optimizer(model, mesh)
    assert opt.partition is not None and len(opt.buckets) == 4
    # The output bias is a scalar. One of the two owners receives an empty slice.
    for step in range(3):
        x = torch.randn(10, 3)
        local = x[mesh.dp.index :: mesh.dp.size]
        opt.zero_grad()
        oracle.zero_grad()
        (ref(x).square().sum() / 10).backward()
        before = mesh.dp.calls["reduce_scatter"]
        (model(local[:2]).square().sum() / 10).backward()
        assert mesh.dp.calls["reduce_scatter"] == before
        assert all(p.grad is not None for p in model.parameters())
        if step != 1:
            opt.arm()
            with pytest.raises(RuntimeError, match="already armed"):
                opt.arm()
        # Confirm that an upper layer releases its full gradients before
        # backward reaches the input layer.
        observed = []
        inputs = local[2:].clone().requires_grad_()
        inputs.register_hook(lambda _grad, seen=observed: seen.append(model[2].weight.grad is None))
        (model(inputs).square().sum() / 10).backward()
        assert observed == [step != 1]
        assert mesh.dp.calls["reduce_scatter"] == before + (0 if step == 1 else 4)
        opt.prepare()
        assert opt.partition.launched_in_backward == (0 if step == 1 else 4)
        assert mesh.dp.calls["reduce_scatter"] == before + 4
        assert all(p.grad is None for p in model.parameters())
        for actual, expected in zip(model.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(opt.gradient(actual), local_part(expected.grad, mesh.dp))
        opt.step(0.002)
        oracle.step()
        for actual, expected in zip(model.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    # A rank with an unused output layer must still match DP collective order.
    opt.zero_grad()
    opt.arm()
    if mesh.rank:
        model(x).sum().backward()
    else:
        model[0](x).sum().backward()
    with pytest.raises(RuntimeError, match="unused"):
        opt.prepare()
    opt.close()
    model.zero_grad(set_to_none=True)
    model(x).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.distributed
def test_async_gradient_sharding(tmp_path):
    launch(
        tmp_path,
        ParallelConfig(dp=2, zero=2, bucket_mb=0.000001, timeout_s=60, validate_collectives=True),
        _stage_two_overlap,
    )


def _dp(mesh):
    for strategy in ("parameter", "flat", "bucket", "async"):
        torch.manual_seed(1)
        m = torch.nn.Sequential(torch.nn.Linear(4, 7), torch.nn.Tanh(), torch.nn.Linear(7, 3))
        ref = torch.nn.Sequential(torch.nn.Linear(4, 7), torch.nn.Tanh(), torch.nn.Linear(7, 3))
        ref.load_state_dict(m.state_dict())
        r = GradientReducer(m, mesh.dp, strategy, 0.00001)
        x = torch.randn(8, 4)
        ref(x).sum().backward()
        with r.no_sync():
            m(x[mesh.rank :: 2][:2]).sum().backward()
        r.arm()
        m(x[mesh.rank :: 2][2:]).sum().backward()
        r.finish()
        for a, b in zip(m.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(2 * a.grad, b.grad)
        m.zero_grad()
        r.arm()
        if mesh.rank:
            m(x).sum().backward()
        else:
            m[0](x).sum().backward()
        with pytest.raises(RuntimeError, match="unused"):
            r.finish()
        r.close()
    scaler = LossScaler(64, True)
    finite, _ = scaler.unscale_and_clip(
        [(torch.tensor([float("inf") if mesh.rank else 1.0]), False)], mesh, 1
    )
    assert not finite and scaler.scale == 32


@pytest.mark.distributed
def test_zero_stages(tmp_path):
    launch(tmp_path, ParallelConfig(dp=2, bucket_mb=0.003, timeout_s=60), _zero)


@pytest.mark.distributed
def test_reducers(tmp_path):
    launch(tmp_path, ParallelConfig(dp=2, timeout_s=60), _dp)
