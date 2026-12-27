"""Optional service tests use a temporary root and offline CPU training."""

import json
import os
import secrets
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import pytest

from titantrain.config import Config
from titantrain.monitor.events import atomic_json
from titantrain.monitor.jobs import Registry, safe_path, tail
from titantrain.provenance import provenance

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from titantrain.monitor.server import create_app


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for key in (
        "TITANTRAIN_DSN",
        "TITANTRAIN_ADMIN_TOKEN",
        "TITANTRAIN_PROFILES",
        "TITANTRAIN_READ_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)


def test_tail_and_guards(tmp_path):
    events = tmp_path / "metrics.jsonl"
    events.write_text('{"step":1}\n{"step":2}\n{"ste', encoding="utf-8")
    assert tail(events, 1) == [{"step": 2}]
    events.write_text('{"step":1}\n{"step":2}\n{"step":3}\n{"step":2,"restart_count":1}\n')
    assert tail(events, 8) == [{"step": 1}, {"step": 2, "restart_count": 1}]
    for path in ("../elsewhere", "/root", "a/b", "..", "\\escape", ""):
        with pytest.raises(ValueError):
            safe_path(tmp_path, path)
    reg = Registry(tmp_path)
    reg.create("job", "debug")
    reg.set("job", "completed", 0)
    assert reg.get("job") == ("debug", "completed", 0)


def test_rank_profile_has_no_symbol_names_or_arguments(tmp_path):
    run = tmp_path / "trace"
    atomic_json(run / "status.json", {"state": "completed"})
    profile = json.loads(Path("docs/results/gpu-profile.json").read_bytes())
    path = run / "rank-1.profile.json"
    profile["regions"]["private"] = profile["regions"]["forward"]
    profile["top_cpu_ops"] = [{"name": "private"}]
    profile["devices"][0]["top_kernels"] = [{"name": "private"}]
    atomic_json(path, profile)
    client = TestClient(create_app(tmp_path))
    url = "/api/runs/trace?rank=1"
    assert client.get("/api/runs/trace").json()["trace"] is None
    assert client.get("/api/runs/trace?rank=-1").status_code == 422
    result = client.get(url).json()["trace"]
    assert result["devices"][0]["compute"]["events"] > 0
    assert "private" not in json.dumps(result)
    profile["devices"][0]["nccl_overlap_fraction"] = 2
    atomic_json(path, profile)
    assert client.get(url).json()["trace"] is None
    path.write_bytes(b"x" * (256 * 1024 + 1))
    assert client.get(url).json()["trace"] is None


def test_read_only(tmp_path, monkeypatch):
    empty = TestClient(create_app(tmp_path / "absent"))
    assert empty.get("/api/runs").json() == []
    assert not (tmp_path / "absent").exists()
    run = tmp_path / "smoke"
    cfg = Config()
    atomic_json(run / "config.json", cfg.to_dict())
    source = provenance()
    atomic_json(run / "environment-0.json", source)
    atomic_json(run / "status.json", {"state": "completed"})
    atomic_json(run / "plan.json", {"stages": [{"estimated_peak": 512}]})
    atomic_json(
        run / "checkpoints" / "step-broken" / "manifest.json",
        {"tag": "step-broken", "shards": [None]},
    )
    (run / "metrics.jsonl").write_text(json.dumps({"step": 1, "loss": 4.2}) + "\n")
    client = TestClient(create_app(tmp_path))
    assert client.get("/healthz").json()["ok"]
    assert client.get("/api/runs").json()[0]["last"]["loss"] == 4.2
    info = client.get("/api/runs/smoke").json()
    assert info["source_sha256"] == source["source_sha256"]
    assert info["batch"] == cfg.batch_size and info["stage_estimates"] == [512]
    assert info["checkpoints"] == []
    assert client.get("/api/runs/smoke/metrics").json() == [{"step": 1, "loss": 4.2}]
    assert client.get("/api/runs/missing").status_code == 404
    assert client.get("/api/schedule?pp=2&microbatches=3").json()["idle"] == pytest.approx(0.25)
    assert client.post("/api/jobs", json={"profile": "debug"}).status_code == 403
    assert not (tmp_path / ".jobs.sqlite3").exists()
    monkeypatch.setenv("TITANTRAIN_READ_TOKEN", "testread")
    private = TestClient(create_app(tmp_path))
    assert private.get("/api/runs").status_code == 401
    assert private.get("/api/runs", headers={"Authorization": "Bearer testread"}).status_code == 200


@pytest.mark.integration
@pytest.mark.services
@pytest.mark.skipif(
    not os.getenv("TITANTRAIN_TEST_POSTGRES"), reason="set a disposable test PostgreSQL DSN"
)
def test_postgres_registry(tmp_path):
    """Exercise the PostgreSQL registry in an isolated, short-lived schema."""
    psycopg = pytest.importorskip("psycopg")
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    url = os.environ["TITANTRAIN_TEST_POSTGRES"]
    name = "titan_test_" + secrets.token_hex(8)
    schema = sql.Identifier(name)
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        try:
            dsn = make_conninfo(url, options=f"-csearch_path={name}")
            first = Registry(tmp_path, dsn)
            first.create("local-test", "debug")
            second = Registry(tmp_path, dsn)
            assert second.get("local-test") == ("debug", "queued", None)
            second.set("local-test", "completed", 0)
            assert first.get("local-test") == ("debug", "completed", 0)
            assert first.get("missing") is None
            assert not (tmp_path / ".jobs.sqlite3").exists()
        finally:
            admin.execute(sql.SQL("DROP TABLE IF EXISTS {}.titan_jobs").format(schema))
            admin.execute(sql.SQL("DROP SCHEMA {}").format(schema))


@pytest.mark.parametrize("state", ["completed", "interrupted"])
def test_stop_after_worker_published_final_status(tmp_path, monkeypatch, state):
    # The worker writes the terminal status before the launcher thread reaps it.
    monkeypatch.setenv("TITANTRAIN_ADMIN_TOKEN", "testkey")
    monkeypatch.setenv("TITANTRAIN_PROFILES", str(tmp_path))
    app = create_app(tmp_path)
    registry = app.state.jobs.registry
    registry.create("debug", "debug")
    registry.set("debug", "running")
    directory = tmp_path / "debug"
    atomic_json(directory / "status.json", {"state": state})
    response = TestClient(app).post(
        "/api/jobs/debug/stop", headers={"Authorization": "Bearer testkey"}
    )
    assert response.status_code == 409
    assert not (directory / ".stop").exists()
    assert registry.get("debug") == ("debug", "running", None)


@pytest.mark.integration
def test_controlled_launch(tmp_path, monkeypatch):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "debug.toml").write_text("""
[model]
vocab_size = 64
context = 4
dim = 16
hidden = 32
layers = 1
[train]
device = "cpu"
steps = 2
[run]
checkpoint_every = 1
""")
    monkeypatch.setenv("TITANTRAIN_ADMIN_TOKEN", "testkey")
    monkeypatch.setenv("TITANTRAIN_PROFILES", str(profiles))
    monkeypatch.setenv(
        "PYTHONPATH", os.path.abspath("src") + os.pathsep + os.getenv("PYTHONPATH", "")
    )
    app = create_app(tmp_path / "runs")
    client = TestClient(app)
    auth = {"Authorization": "Bearer testkey"}
    assert client.get("/api/profiles").json() == ["debug"]
    assert client.post("/api/jobs", json={"profile": "debug"}).status_code == 401
    assert client.post("/api/jobs", headers=auth, json={"profile": "../../file"}).status_code == 409
    assert (
        client.post(
            "/api/jobs", headers=auth, json={"profile": "debug", "argv": "unsafe"}
        ).status_code
        == 422
    )
    # The two-step job can finish before the second HTTP request. Hold the
    # real worker at startup until the controller has persisted the request.
    popen = subprocess.Popen
    with ExitStack() as gate:

        def paused_worker(command, **kwargs):
            assert command[1:3] == ["-m", "titantrain"]
            start = (
                "import runpy, sys; sys.stdin.buffer.read(1); "
                "runpy.run_module('titantrain', run_name='__main__', alter_sys=True)"
            )
            kwargs["stdin"] = subprocess.PIPE
            worker = popen([command[0], "-c", start, *command[3:]], **kwargs)
            gate.enter_context(worker.stdin)
            return worker

        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "Popen", paused_worker)
            request = client.post("/api/jobs", headers=auth, json={"profile": "debug"})
        assert request.status_code == 202
        name = request.json()["name"]
        stop = client.post(f"/api/jobs/{name}/stop", headers=auth)
        assert stop.status_code == 202
        assert (tmp_path / "runs" / name / ".stop").is_file()
        assert client.post(f"/api/jobs/{name}/stop", headers=auth).status_code == 409

    def wait():
        end = time.monotonic() + 150
        while time.monotonic() < end and name in app.state.jobs.active:
            time.sleep(0.1)
        assert name not in app.state.jobs.active, "worker did not exit before the deadline"
        result = client.get(f"/api/runs/{name}").json()
        assert result["status"] != "failed", (tmp_path / "runs" / name / "launcher.log").read_text()
        return result

    status = wait()
    assert status["status"] == "interrupted" and len(status["checkpoints"]) == 1
    assert status["last"]["step"] == 1
    resumed = client.post("/api/jobs", headers=auth, json={"profile": "debug", "resume": name})
    assert resumed.status_code == 202
    status = wait()
    assert status["status"] == "completed" and status["last"]["step"] == 2
    assert not (tmp_path / "runs" / name / ".stop").exists()
