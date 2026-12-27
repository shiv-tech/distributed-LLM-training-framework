"""Exercise actual state replay with injected allocation failures and fresh groups."""

import json
import os
from dataclasses import replace

import pytest
import torch
from distributed_utils import launch

from titantrain.checkpoint import CheckpointError
from titantrain.config import (
    Config,
    DataConfig,
    ModelConfig,
    ParallelConfig,
    RunConfig,
    TrainConfig,
)
from titantrain.parallel.topology import Mesh
from titantrain.recovery import record_oom, restart_config, single_writer
from titantrain.trainer import train


@pytest.mark.parametrize("interval", [0, 1])
def test_new_launch_cannot_mix_outputs(tmp_path, interval):
    cfg = Config(
        model=ModelConfig(64, 8, 16, 2, 4, 1, 32),
        train=TrainConfig(steps=1, device="cpu"),
        run=RunConfig(str(tmp_path), checkpoint_every=interval),
    )
    with single_writer(cfg, Mesh()), pytest.raises(RuntimeError, match="active writer"):
        train(cfg)
    train(cfg)
    before = {path: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    with pytest.raises(CheckpointError, match="--resume"):
        train(cfg)
    assert all(path.read_bytes() == original for path, original in before.items())
    if interval:
        assert train(replace(cfg, run=replace(cfg.run, resume=True))).step == 1


def test_restart_after_oom(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "job/17")
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "0")
    cfg = Config(
        model=ModelConfig(64, 8, 16, 2, 4, 1, 32),
        train=TrainConfig(steps=3, micro_batch=4, accumulation=2, device="cpu"),
        data=DataConfig(synthetic_samples=40),
        run=RunConfig(str(tmp_path), checkpoint_every=1, asynchronous=False, oom_backoff=True),
    )

    def fault(row):
        if row["step"] == 2:
            raise torch.OutOfMemoryError("injected")

    with pytest.raises(torch.OutOfMemoryError, match="injected"):
        train(cfg, (fault,))
    assert json.loads((tmp_path / "status.json").read_text())["retry_micro_batch"] == 2
    assert list(tmp_path.glob("oom-*.txt"))
    assert restart_config(cfg, Mesh()) == cfg
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "1")
    adapted = restart_config(cfg, Mesh())
    assert adapted.batch_size == cfg.batch_size == 8
    assert adapted.train.micro_batch == 2 and adapted.run.resume
    rows = []
    progress = train(cfg, (rows.append,))
    assert [row["step"] for row in rows] == [2, 3]
    assert progress.cursor == 24
    assert record_oom(adapted, 0) == 1
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "2")
    smallest = restart_config(cfg, Mesh())
    assert smallest.train.micro_batch == 1
    assert record_oom(smallest, 0) is None
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "another job")
    assert restart_config(cfg, Mesh()).train.micro_batch == 4
    disabled = replace(cfg, run=replace(cfg.run, oom_backoff=False))
    assert record_oom(disabled, 0) is None
    assert restart_config(disabled, Mesh()) == disabled


def _backoff(mesh):
    # Give ranks distinct local scratch. Only one survivor has the failure record.
    folder = os.path.join(os.environ["TT_OOM_TMP"], str(mesh.rank))
    cfg = Config(
        parallel=mesh.config,
        train=TrainConfig(micro_batch=5, global_batch=17),
        run=RunConfig(folder, oom_backoff=True),
    )
    os.environ.update(TORCHELASTIC_RUN_ID="retry", TORCHELASTIC_RESTART_COUNT="0")
    if mesh.rank:
        record_oom(cfg, mesh.rank)
    os.environ["TORCHELASTIC_RESTART_COUNT"] = "1"
    actual = restart_config(cfg, mesh)
    assert actual.train.micro_batch == 2
    assert actual.batch_size == 17
    mismatch = replace(cfg, run=replace(cfg.run, oom_backoff=bool(mesh.rank)))
    with pytest.raises(ValueError, match="restart settings"):
        restart_config(mismatch, mesh)


@pytest.mark.distributed
def test_collective_backoff(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_OOM_TMP", str(tmp_path))
    launch(tmp_path, ParallelConfig(dp=2), _backoff)
