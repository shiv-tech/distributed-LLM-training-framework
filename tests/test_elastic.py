"""Grow DP from one to two, then shrink to one without resetting optimizer or data."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from distributed_utils import launch

from titantrain.checkpoint import Checkpoints
from titantrain.config import Config, DataConfig, ModelConfig, ParallelConfig, TrainConfig
from titantrain.data.loader import BatchSource
from titantrain.parallel.topology import Mesh
from titantrain.trainer import Trainer


def _config(dp, zero):
    return Config(
        model=ModelConfig(33, 6, 12, 2, 3, 1, 25, bias=False),
        data=DataConfig(synthetic_samples=19),
        parallel=ParallelConfig(dp=dp, zero=zero, elastic=True, timeout_s=90),
        train=TrainConfig(steps=4, global_batch=7, micro_batch=2, device="cpu", decay="constant"),
    )


def _advance(cfg, mesh, path, until):
    runner = Trainer(cfg, mesh)
    with Checkpoints(path, mesh) as store:
        state = store.restore()
        if state:
            runner.load(state)
        source = BatchSource(cfg, mesh, runner.progress.cursor)
        while runner.progress.step < until:
            runner.step(source.next())
        store.save(runner.progress.step, runner.state())
    runner.close()


def _two_replicas(mesh):
    for stage in range(4):
        cfg = _config(2, stage)
        mesh.config = cfg.parallel
        _advance(cfg, mesh, Path(os.environ["TT_ELASTIC_TMP"]) / str(stage), 3)


@pytest.mark.distributed
def test_elastic_trajectory(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_ELASTIC_TMP", str(tmp_path))
    for stage in range(4):
        cfg = _config(1, stage)
        _advance(cfg, Mesh(cfg.parallel), tmp_path / str(stage), 1)
    launch(tmp_path, _config(2, 0).parallel, _two_replicas)
    for stage in range(4):
        cfg = _config(1, stage)
        mesh = Mesh(cfg.parallel)
        _advance(cfg, mesh, tmp_path / str(stage), 4)
        ref = Trainer(cfg, mesh)
        source = BatchSource(cfg, mesh)
        for _ in range(4):
            ref.step(source.next())
        with Checkpoints(tmp_path / str(stage), mesh) as store:
            state = store.restore()
        assert state["progress"]["cursor"] == ref.progress.cursor == 26
        assert state["scheduler"]["updates"] == ref.optimizer.steps == 4
        torch.testing.assert_close(state["model"], ref.stages.state_dict(), atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(
            state["optimizer"]["states"],
            ref.optimizer.state_dict()["states"],
            atol=1e-5,
            rtol=2e-4,
        )
        ref.close()


@pytest.mark.integration
@pytest.mark.launcher
@pytest.mark.skipif(
    os.getenv("TITANTRAIN_TEST_RESTART") != "1", reason="opt-in real torchrun failure"
)
def test_supervisor_after_worker_exit(tmp_path):
    out = tmp_path / "restart"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "--max-restarts=1",
            "--monitor-interval=1",
            "tests/fixtures/worker_exit.py",
            str(out),
        ],
        env={
            **os.environ,
            "TORCH_DISABLE_SHARE_RDZV_TCP_STORE": "1",
            "PYTHONPATH": os.pathsep.join(
                [str(Path("src").resolve()), os.getenv("PYTHONPATH", "")]
            ),
        },
        timeout=600,
        check=True,
    )
    assert (out / "exit-injected").is_file()
    assert json.loads((out / "environment-0.json").read_text())["restart_count"] == 1
    assert json.loads((out / "status.json").read_text())["state"] == "completed"
    # Load the two-worker snapshot into a single worker and compare to uninterrupted training.
    cfg = _config(1, 3)
    mesh = Mesh(cfg.parallel)
    with Checkpoints(out / "checkpoints", mesh) as store:
        state = store.restore()
    assert state["progress"]["cursor"] == 26
    ref = Trainer(cfg, mesh)
    source = BatchSource(cfg, mesh)
    for _ in range(4):
        ref.step(source.next())
    torch.testing.assert_close(state["model"], ref.stages.state_dict(), atol=2e-5, rtol=2e-4)
    ref.close()
