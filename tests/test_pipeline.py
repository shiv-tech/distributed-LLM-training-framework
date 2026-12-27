import pytest
import torch
from distributed_utils import launch

from titantrain.config import Config, ModelConfig, ParallelConfig
from titantrain.model import Transformer
from titantrain.parallel.pipeline import Event, Pipeline, make_stages, plan


@pytest.mark.parametrize("pp", [1, 2, 3, 5])
@pytest.mark.parametrize("m", [1, 2, 7])
@pytest.mark.parametrize(("mode", "chunks"), [("gpipe", 1), ("1f1b", 1), ("interleaved", 2)])
def test_schedule(pp, m, mode, chunks):
    schedule = plan(pp, m, mode, chunks)
    done = set()
    for row in schedule.ticks:
        for rank, e in enumerate(row):
            if e is None:
                continue
            assert e.stage % pp == rank and e not in done
            if e.backward:
                assert Event(e.stage, e.micro, False) in done
                if e.stage + 1 < pp * chunks:
                    assert Event(e.stage + 1, e.micro, True) in done
            elif e.stage:
                assert Event(e.stage - 1, e.micro, False) in done
        done.update(e for e in row if e)
    assert len(done) == 2 * pp * m * chunks
    assert "Simulated" in schedule.render()
    if chunks == 1:
        assert schedule.bubble == pytest.approx((pp - 1) / (pp - 1 + m))
        assert schedule.peak_buffers(0) == (m if mode == "gpipe" else min(m, pp))


def _pipeline(mesh):
    mesh.prime_channels()
    cfg = Config(model=ModelConfig(64, 6, 16, 4, 4, 2, 32, bias=True), parallel=mesh.config)
    model = Transformer(cfg.model)
    stages = make_stages(cfg, mesh)
    runner = Pipeline(stages, mesh, cfg)
    x = torch.arange(42).view(7, 6)
    y = (x + 5) % 64
    y[-1, 2:] = -100
    batches = list(zip(x.split(2), y.split(2), strict=True))
    ref = model.loss(x, y)
    ref.backward()
    count = (y != -100).sum()
    loss = runner.run(batches, 1 / count)
    runner.sync_tied_gradients()
    torch.testing.assert_close(loss / count, ref)
    for stage in stages.values():
        for name, p in stage.named_parameters():
            expected = model.get_parameter(name)
            torch.testing.assert_close(p.grad, expected.grad, atol=2e-6, rtol=3e-5)
    assert runner.stats.peak_buffers == plan(
        2, 4, mesh.config.schedule, mesh.config.chunks
    ).peak_buffers(mesh.pp.index)
    torch.testing.assert_close(runner.run(batches, train=False) / count, ref)
    assert runner.stats.peak_buffers == 0


@pytest.mark.distributed
@pytest.mark.parametrize(("mode", "chunks"), [("gpipe", 1), ("1f1b", 1), ("interleaved", 2)])
def test_pipeline(tmp_path, mode, chunks):
    launch(tmp_path, ParallelConfig(pp=2, schedule=mode, chunks=chunks, timeout_s=40), _pipeline)
