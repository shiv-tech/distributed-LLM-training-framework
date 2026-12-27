"""Measured training windows must describe actual updates and matching inputs."""

import json
import os
import runpy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from distributed_utils import launch

from titantrain.cli import main
from titantrain.config import (
    Config,
    DataConfig,
    ModelConfig,
    ParallelConfig,
    RunConfig,
    TrainConfig,
)
from titantrain.parallel.topology import Mesh
from titantrain.throughput import training
from titantrain.trainer import execution_policy


def _config(output):
    return Config(
        model=ModelConfig(64, 8, 16, 2, 4, 1, 32),
        train=TrainConfig(
            steps=2,
            device="cpu",
            micro_batch=2,
            global_batch=5,
            deterministic=True,
        ),
        data=DataConfig(synthetic_samples=12),
        run=RunConfig(str(output), checkpoint_every=1),
    )


def test_deterministic_policy_restores_runtime_on_failure(monkeypatch, tmp_path):
    key = "CUBLAS_WORKSPACE_CONFIG"
    monkeypatch.delenv(key, raising=False)
    cfg = _config(tmp_path)
    with pytest.raises(RuntimeError), execution_policy(cfg):
        assert os.environ[key] == ":4096:8"
        raise RuntimeError("interrupted")
    assert key not in os.environ
    monkeypatch.setenv(key, ":16:8")
    with execution_policy(cfg):
        assert os.environ[key] == ":16:8"
    assert os.environ[key] == ":16:8"


def test_training_cli_and_measurement_rules(tmp_path):
    cmd = [
        "bench",
        "training",
        "--config",
        str(tmp_path / "config.json"),
        "--warmup",
        "1",
        "--repeats",
        "2",
        "--out",
        str(tmp_path / "bench.json"),
    ]
    run = tmp_path / "unused"
    cfg = _config(run)
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    previous = torch.are_deterministic_algorithms_enabled()
    with execution_policy(cfg):
        assert torch.are_deterministic_algorithms_enabled()
    assert torch.are_deterministic_algorithms_enabled() == previous
    main(cmd)
    assert torch.are_deterministic_algorithms_enabled() == previous
    assert not run.exists()
    report = json.loads((tmp_path / "bench.json").read_bytes())
    assert report["suite"] == "training" and report["world_size"] == 1
    assert report["execution"] == "eager"
    assert report["graph_replays"] == 0 and report["eager_microbatches"] == 4
    assert report["valid_tokens"] == 7 * 8
    assert [row["step"] for row in report["samples"]] == [2, 3]
    assert [row["valid_tokens"] for row in report["samples"]] == [40, 16]
    assert report["ranks"][0]["peak_allocated"] is None
    assert report["ranks"][0]["estimated_peak"] > 0
    assert report["p95_step_ms"] >= report["median_step_ms"] > 0
    assert report["tokens_per_second"] == pytest.approx(56 / report["wall_seconds"])
    assert report["step_tokens_per_second"] == pytest.approx(
        56 / sum(x["step_seconds"] for x in report["samples"])
    )
    with pytest.raises(ValueError, match="positive"):
        training(cfg, Mesh(), 0, 0)
    compare = runpy.run_path("scripts/compare_runs.py")["compare"]
    with pytest.raises(ValueError, match="baseline"):
        compare([report])
    with pytest.raises(ValueError, match="skipped"):
        compare([report, {**report, "overflows": 1}])
    with pytest.raises(ValueError, match="workload"):
        compare([report, {**report, "workload_sha256": None}])
    with pytest.raises(ValueError, match="training reports"):
        compare([report, {**report, "type": "simulated"}])
    publish = runpy.run_path("scripts/share_measurements.py")["summarize"]
    shared = publish(tmp_path / "bench.json")
    assert shared["execution"] == "eager"
    assert shared["graph_replays"] == 0 and shared["eager_microbatches"] == 4
    assert shared["ranks"] == report["ranks"]
    assert shared["samples"] == report["samples"]
    assert "revision" not in shared


def _measure_pair(mesh):
    output = Path(os.environ["TT_MEASUREMENT_TMP"])
    config = replace(_config(output / "run"), parallel=mesh.config)
    result = training(config, mesh, 1, 2)
    if mesh.rank:
        assert not result
    else:
        (output / "parallel.json").write_text(json.dumps(result, allow_nan=False))


@pytest.mark.distributed
def test_measured_distributed_training(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_MEASUREMENT_TMP", str(tmp_path))
    launch(tmp_path, ParallelConfig(dp=2, zero=2, timeout_s=90), _measure_pair)
    one = training(_config(tmp_path / "run"), Mesh(), 1, 2)
    two = json.loads((tmp_path / "parallel.json").read_bytes())
    assert [r["dp"] for r in two["ranks"]] == [0, 1]
    assert all(r["payload_bytes"] > 0 for r in two["ranks"])
    assert two["wall_seconds"] == max(r["wall_seconds"] for r in two["ranks"])
    comparison = runpy.run_path("scripts/compare_runs.py")["compare"]([one, two])
    a, b = comparison["samples"]
    assert a["execution"] == b["execution"] == "eager"
    assert a["throughput_ratio"] == 1.0
    assert b["throughput_ratio"] == pytest.approx(
        two["tokens_per_second"] / one["tokens_per_second"]
    )
    assert b["relative_efficiency"] == pytest.approx(b["throughput_ratio"] / 2)
    assert b["max_loss_difference"] < 1e-5
