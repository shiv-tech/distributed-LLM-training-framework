"""Training replay must preserve accumulation, dropout, short batches and restart."""

from dataclasses import replace

import pytest
import torch

from titantrain.checkpoint import Checkpoints
from titantrain.config import Config, DataConfig, ModelConfig, ParallelConfig, TrainConfig
from titantrain.data.loader import BatchSource
from titantrain.parallel.topology import Mesh
from titantrain.trainer import Trainer


@pytest.mark.parametrize(
    "option",
    [
        {"device": "cpu"},
        {"recompute": 1},
        {"offload_activations": True},
        {"precision": "fp8"},
        {"mode": "qlora"},
    ],
)
def test_graph_rejects_unsupported_modes(option):
    with pytest.raises(ValueError, match="training graphs"):
        TrainConfig(cuda_graph=True, **option)


def test_graph_requires_a_fixed_cuda_worker():
    policy = TrainConfig(cuda_graph=True, global_batch=4)
    for parallel in (ParallelConfig(tp=2), ParallelConfig(zero=1), ParallelConfig(elastic=True)):
        with pytest.raises(ValueError, match="fixed worker"):
            Config(parallel=parallel, train=policy)
    with pytest.raises(ValueError, match="1f1b"):
        Config(parallel=ParallelConfig(schedule="gpipe"), train=policy)
    with pytest.raises(ValueError, match="requires a CUDA device"):
        Trainer(Config(train=policy), Mesh())


device_test = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _config(backend="torch", precision="fp32", dropout=0.0):
    return Config(
        model=ModelConfig(128, 17, 64, 2, 4, 1, 96, window=9, dropout=dropout),
        data=DataConfig(synthetic_samples=11),
        train=TrainConfig(
            device="cuda",
            steps=5,
            global_batch=5,
            micro_batch=2,
            kernel=backend,
            precision=precision,
            cuda_graph=True,
            loss_scale=512.0,
            decay="constant",
        ),
    )


def _history(cfg, mesh, restart=None):
    trainer = Trainer(cfg, mesh)
    source = BatchSource(cfg, mesh)
    history = []
    try:
        for step in range(5):
            if step == 2 and restart:
                with Checkpoints(restart, mesh) as store:
                    store.save(step, trainer.state(), False)
                    state = store.restore()
                trainer.close()
                trainer = Trainer(cfg, mesh)
                trainer.load(state)
                source = BatchSource(cfg, mesh, trainer.progress.cursor)
            trainer.scaler.scale = [512.0, 64.0, 4.0, 1024.0, 256.0][step]
            batch = source.next()
            batch.microbatches[0][1][0, : step + 1] = -100
            row = trainer.step(batch)
            if cfg.train.cuda_graph:
                assert row["graph_replays"] == (0 if step == 2 else 2)
                assert row["eager_microbatches"] == 1
            assert row["updates"] == step + 1 and not row["skipped"]
            history.append([row["loss"], row["grad_norm"], row["valid_tokens"]])
            if step == 1:
                # Validation stays eager and must leave the next replay trainable.
                history.append([trainer.evaluate()["validation_loss"], 0, 0])
        return (
            torch.tensor(history, dtype=torch.float64),
            {k: v.cpu() for k, v in trainer.stages.state_dict().items()},
            {
                p.name: {k: v.cpu() for k, v in p.state.items()}
                for p in trainer.optimizer.slots.values()
            },
            torch.cuda.get_rng_state(mesh.device),
        )
    finally:
        trainer.close()


@pytest.mark.cuda
@device_test
@pytest.mark.parametrize(
    ("backend", "precision", "dropout"),
    [
        ("torch", "fp32", 0.0),
        ("torch", "fp32", 0.2),
        ("torch", "fp16", 0.1),
        ("triton", "fp16", 0.0),
        pytest.param("native", "fp32", 0.0, marks=pytest.mark.native),
    ],
)
def test_graph_matches_training_and_optimizer(backend, precision, dropout, tmp_path):
    if backend == "native":
        pytest.importorskip("_titantrain_cuda")
    if backend == "triton":
        pytest.importorskip("triton")
    cfg = _config(backend, precision, dropout)
    mesh = Mesh(device=torch.device("cuda", torch.cuda.current_device()))
    expected = _history(replace(cfg, train=replace(cfg.train, cuda_graph=False)), mesh)
    result = _history(cfg, mesh)
    for actual in (result, _history(cfg, mesh, tmp_path / "restart")):
        torch.testing.assert_close(actual[0], expected[0], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(actual[1], expected[1], rtol=2e-4, atol=1e-5)
        torch.testing.assert_close(actual[2], expected[2], rtol=2e-4, atol=1e-6)
        assert torch.equal(actual[3], expected[3])


@pytest.mark.cuda
@device_test
def test_graph_overflow_and_storage_guard():
    cfg = _config(precision="fp16")
    mesh = Mesh(device=torch.device("cuda", torch.cuda.current_device()))
    runner = Trainer(cfg, mesh)
    batches = BatchSource(cfg, mesh)
    try:
        runner.scaler.scale = 2.0**30
        before = {k: v.clone() for k, v in runner.stages.state_dict().items()}
        row = runner.step(batches.next())
        assert row["skipped"] and row["updates"] == 0 and row["loss_scale"] == 2.0**29
        assert all(torch.equal(before[k], v) for k, v in runner.stages.state_dict().items())
        runner.scaler.scale = 128
        assert runner.step(batches.next())["updates"] == 1
        with torch.no_grad():
            p = next(runner.stages.parameters())
            p.set_(p.detach().clone())
        with pytest.raises(RuntimeError, match="storage changed"):
            runner.step(batches.next())
    finally:
        runner.close()
