"""Verify the parity checker against real snapshots and intentional discrepancies."""

import json
import math
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from distributed_utils import launch

from titantrain.checkpoint import Checkpoints
from titantrain.cli import main
from titantrain.config import Config, ModelConfig, ParallelConfig, TrainConfig
from titantrain.data.loader import BatchSource
from titantrain.parallel.topology import Mesh
from titantrain.parity import compare_checkpoints
from titantrain.trainer import Trainer


def _snapshot(path, mesh, edit=None):
    cfg = Config(
        model=ModelConfig(35, 5, 12, 2, 3, 1, 25, bias=True, norm="layer"),
        parallel=mesh.config,
        train=TrainConfig(device="cpu", steps=3, global_batch=5, micro_batch=2),
    )
    trainer = Trainer(cfg, mesh)
    try:
        source = BatchSource(cfg, mesh)
        for _ in range(2):
            trainer.step(source.next())
        state = trainer.state()
        if edit:
            edit(state)
        with Checkpoints(path, mesh) as store:
            return store.save(2, state, False)
    finally:
        trainer.close()


def test_local_scratch_directories_share_a_policy():
    p = ParallelConfig(dp=2, zero=2, nvme_dir="/first")
    assert p.shared_settings() == replace(p, nvme_dir="/second").shared_settings()
    assert p.shared_settings() != replace(p, nvme_dir="").shared_settings()


def _owners(mesh):
    for stage in (0, 1, 2, 3):
        mesh.config = replace(mesh.config, zero=stage)
        _snapshot(Path(os.environ["TT_PARITY_DIR"]) / str(stage), mesh)


@pytest.mark.distributed
def test_owner_parity(tmp_path, monkeypatch):
    ref = tmp_path / "dense"
    _snapshot(ref, Mesh())
    monkeypatch.setenv("TT_PARITY_DIR", str(tmp_path))
    launch(tmp_path, ParallelConfig(dp=2, bucket_mb=0.001), _owners)
    for stage in (0, 1, 2, 3):
        result = compare_checkpoints(ref, tmp_path / str(stage))
        assert result["matched"] and result["updates"] == 2
        assert result["zero"] == stage and result["world_size"] == 2
        assert result["moments"]["elements"] >= 2 * result["parameters"]
        assert result["weights"]["elements"] >= result["parameters"]


def test_compare_finds_numerical_discrepancies(tmp_path):
    ref, alt = tmp_path / "ref", tmp_path / "alt"
    _snapshot(ref, Mesh())
    report = tmp_path / "comparison.json"
    args = ["compare", str(ref), str(alt), "--out", str(report)]

    def edit(state):
        key = "0.blocks.0.attention.q.weight"
        state["model"][key].flatten()[1] += 0.25
        state["optimizer"]["states"][key]["v"][0] += 0.5

    _snapshot(alt, Mesh(), edit)
    with pytest.raises(SystemExit) as problem:
        main(args)
    assert problem.value.code == 1
    result = json.loads(report.read_bytes())
    assert not result["matched"]
    for key, error in [("weights", 0.25), ("moments", 0.5)]:
        assert result[key]["outside_tolerance"] == 1
        assert result[key]["max_abs_error"] == pytest.approx(error)
        assert "attention.q.weight" in result[key]["worst"]
    main([*args, "--atol", "0.6"])
    assert json.loads(report.read_bytes())["matched"]
    with pytest.raises(SystemExit) as invalid:
        main([*args, "--out", str(ref / "manifest.json")])
    assert invalid.value.code == 2


@pytest.mark.parametrize(
    "change,message",
    [
        ("nan", "non-finite"),
        ("progress", "progress"),
        ("batch", "batch"),
        ("missing", "optimizer keys"),
        ("moments", "moments"),
    ],
)
def test_incomparable_generations(tmp_path, change, message):
    def edit(state):
        if change == "nan":
            next(iter(state["model"].values())).flatten()[0] = torch.nan
        if change == "progress":
            state["progress"]["cursor"] += 1
        if change == "batch":
            state["config"]["train"]["global_batch"] += 1
        if change == "missing":
            state["model"].popitem()
        if change == "moments":
            next(iter(state["optimizer"]["states"].values())).pop("m")

    dense, candidate = tmp_path / "dense", tmp_path / "candidate"
    _snapshot(dense, Mesh())
    _snapshot(candidate, Mesh(), edit)
    with pytest.raises(ValueError, match=message):
        compare_checkpoints(dense, candidate)


def test_compare_does_not_fall_back_on_corruption(tmp_path):
    ref, alt = tmp_path / "ref", tmp_path / "alt"
    _snapshot(ref, Mesh())
    _snapshot(alt, Mesh())
    newest = _snapshot(alt, Mesh())
    assert compare_checkpoints(ref, alt, rtol=0, atol=0)["matched"]
    (alt / newest / "rank-000000.pt").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="corrupt"):
        compare_checkpoints(ref, alt)
    with pytest.raises(ValueError, match="tolerances"):
        compare_checkpoints(ref, alt, atol=math.inf)
    with pytest.raises(ValueError, match="distinct"):
        compare_checkpoints(ref, ref)
