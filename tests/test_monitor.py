"""Local observability integrations. The tests use only loopback or temporary file stores."""

import json
import socket
import sys
import threading
import urllib.request
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
import torch

from titantrain.config import Config, RunConfig
from titantrain.monitor.events import Events, GPUCounters, Profiler
from titantrain.monitor.jobs import tail
from titantrain.parallel.topology import Mesh

ROW = {"step": 1, "loss": 2.75, "step_seconds": 0.03, "tokens_per_second": 126.0}


@pytest.mark.parametrize(
    ("visible", "identity", "expected"),
    [
        ("2,0", "ab12", "GPU-ab12"),
        ("2,0", "GPU-ab12", "GPU-ab12"),
        ("2,0", None, 2),
        ("MIG-ef34", "ab12", "MIG-ef34"),
    ],
)
def test_nvml_matches_runtime_device(monkeypatch, visible, identity, expected):
    calls = []
    nvml = SimpleNamespace(
        nvmlInit=lambda: calls.append("opened"),
        nvmlShutdown=lambda: calls.append("closed"),
        nvmlDeviceGetHandleByIndex=int,
        nvmlDeviceGetHandleByUUID=str,
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _i: SimpleNamespace(uuid=identity)
    )
    counters = GPUCounters(torch.device("cuda", 0))
    assert counters.handle == expected
    counters.close()
    assert calls == ["opened", "closed"]


def test_json_repair_and_nonfinite(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"step":0}\n{"step":1')
    events = Events(Config(run=RunConfig(str(tmp_path))), Mesh())
    try:
        events.emit(ROW | {"grad_norm": float("inf")})
    finally:
        events.close()
    rows = tail(path, 3)
    assert [r["step"] for r in rows] == [0, 1]
    assert rows[-1]["grad_norm"] is None
    assert rows[-1]["loss"] == 2.75


@pytest.mark.integration
@pytest.mark.services
def test_tensorboard(tmp_path):
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = Events(Config(run=RunConfig(str(tmp_path), tensorboard=True)), Mesh())
    try:
        events.emit(ROW)
    finally:
        events.close()
    log = EventAccumulator(str(tmp_path / "tensorboard")).Reload()
    assert log.Scalars("loss")[0].value == 2.75


@pytest.mark.integration
@pytest.mark.services
def test_prometheus(tmp_path):
    pytest.importorskip("prometheus_client")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    events = Events(Config(run=RunConfig(str(tmp_path), prometheus_port=port)), Mesh())
    try:
        events.emit(ROW)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as response:
            assert b"titantrain_loss 2.75" in response.read()
    finally:
        events.close()


@pytest.mark.integration
@pytest.mark.services
def test_otlp(tmp_path, monkeypatch):
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    received = []

    class Sink(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_COMPRESSION", "none")
    with HTTPServer(("127.0.0.1", 0), Sink) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1/traces"
            events = Events(Config(run=RunConfig(str(tmp_path), otlp=url)), Mesh())
            try:
                events.emit(ROW)
            finally:
                events.close()
        finally:
            server.shutdown()
            thread.join(5)
    trace = ExportTraceServiceRequest.FromString(received[0])
    span = trace.resource_spans[0].scope_spans[0].spans[0]
    assert span.name == "train.step"
    assert next(a for a in span.attributes if a.key == "loss").value.double_value == 2.75


@pytest.mark.integration
@pytest.mark.services
def test_mlflow(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_LOGGING", "false")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    for key in ("MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_NAME", "MLFLOW_EXPERIMENT_ID"):
        monkeypatch.delenv(key, raising=False)
    mlflow = pytest.importorskip("mlflow")
    events = Events(Config(run=RunConfig(str(tmp_path / "run"), mlflow=True)), Mesh())
    try:
        run_id = mlflow.active_run().info.run_id
        events.emit(ROW)
    finally:
        events.close()
    record = mlflow.get_run(run_id)
    assert record.data.metrics["loss"] == 2.75
    assert record.data.params["model.dim"] == "128"


def test_profiler(tmp_path):
    cfg = replace(Config(), run=RunConfig(str(tmp_path), profile_steps=1))
    profiler = Profiler(cfg, Mesh())
    try:
        torch.ones(5).square().sum()
        profiler.step()
    finally:
        profiler.close()
    trace = json.loads((tmp_path / "rank-0.trace.json").read_text(encoding="utf-8"))
    assert any(e.get("name") == "aten::square" for e in trace["traceEvents"])


def test_profiled_training_regions(tmp_path):
    from titantrain.config import ModelConfig, TrainConfig
    from titantrain.monitor.trace import read_trace, recording
    from titantrain.trainer import train

    cfg = Config(
        model=ModelConfig(64, 8, 16, 2, 4, 1, 32),
        train=TrainConfig(steps=2, device="cpu", evaluate_every=1, eval_batches=1),
        run=RunConfig(str(tmp_path), profile_steps=1),
    )
    train(cfg)
    assert not recording.get()
    data = read_trace(tmp_path / "rank-0.trace.json")
    assert data["cpu_ops"]["events"] and not data["devices"]
    for name in ("optimizer", "input", "backward", "validation", "synchronize"):
        assert data["regions"][name]["events"] == 1
    assert data["regions"]["forward"]["events"] == 2
