"""Configuration contracts that do not require a live scheduler."""

import json
from pathlib import Path

import pytest

from titantrain.config import Config


def test_dashboard_metric_contract():
    path = Path("deploy/monitor/dashboards/training.json")
    board = json.loads(path.read_text())
    targets = [t["expr"] for panel in board["panels"] for t in panel["targets"]]
    assert len(targets) == len(set(targets))
    assert "titantrain_tokens_per_second" in targets and "titantrain_loss" in targets
    assert all(t.startswith(("titantrain_", "DCGM_FI_")) for t in targets)


def test_manifests():
    yaml = pytest.importorskip("yaml")
    for path in [
        *Path(".github/workflows").glob("*.yml"),
        Path("compose.yaml"),
        *Path("deploy/monitor").rglob("*.yaml"),
        Path("deploy/monitor/prometheus.yml"),
    ]:
        assert yaml.safe_load(path.read_text())
    chart = Path("deploy/helm/titantrain")
    values = yaml.safe_load((chart / "values.yaml").read_text())
    config = Config.load(values["config"])
    assert values["nodes"] * values["workersPerNode"] == config.parallel.world_size
    pvc = yaml.safe_load(Path("deploy/kubernetes/runs-pvc.yaml").read_text())
    assert pvc["metadata"]["name"] == values["checkpointClaim"]
    assert pvc["spec"]["accessModes"] == ["ReadWriteMany"]
