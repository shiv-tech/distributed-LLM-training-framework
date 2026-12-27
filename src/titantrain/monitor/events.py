"""Structured training events and optional sinks. No service is contacted by default."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from ..config import Config
from ..parallel.topology import Mesh
from ..planning import estimate_stages
from ..provenance import provenance
from ..runtime import hardware
from .files import atomic_json as atomic_json
from .trace import recording

log = logging.getLogger(__name__)


class GPUCounters:
    def __init__(self, device: torch.device):
        self.handle: Any = None
        self.nvml: Any = None
        if device.type != "cuda":
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nvml = pynvml
            index = device.index if device.index is not None else torch.cuda.current_device()
            ids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            explicit = ids[index].strip() if len(ids) > index else ""
            # CUDA and NVML ordinals may differ, especially with PCI reordering,
            # device masks and containers. Prefer the actual runtime device UUID.
            identity = getattr(torch.cuda.get_device_properties(index), "uuid", None)
            if explicit.startswith("MIG-"):
                gpu = explicit
            elif identity:
                gpu = str(identity)
                if not gpu.startswith(("GPU-", "MIG-")):
                    gpu = "GPU-" + gpu
            else:
                gpu = explicit or str(index)
            if gpu.isdigit():
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(int(gpu))
            else:
                self.handle = pynvml.nvmlDeviceGetHandleByUUID(gpu)
        except Exception as exc:
            log.info("NVML unavailable: %s", exc)

    def sample(self) -> dict:
        metrics = {}
        if self.handle is not None:
            n, h = self.nvml, self.handle
            for key, read in {
                "gpu_util_pct": lambda: n.nvmlDeviceGetUtilizationRates(h).gpu,
                "power_w": lambda: n.nvmlDeviceGetPowerUsage(h) / 1000,
                "temperature_c": lambda: n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU),
                "device_used_bytes": lambda: n.nvmlDeviceGetMemoryInfo(h).used,
            }.items():
                try:
                    metrics[key] = read()
                except n.NVMLError:
                    continue
        return metrics

    def close(self) -> None:
        if self.nvml:
            self.nvml.nvmlShutdown()


class Events:
    """One append-only JSONL file per rank. Scalar experiment sinks run on rank zero."""

    def __init__(self, cfg: Config, mesh: Mesh):
        self.mesh = mesh
        self.restart_count = int(os.getenv("TORCHELASTIC_RESTART_COUNT", "0"))
        self.root = Path(cfg.run.output)
        self.root.mkdir(parents=True, exist_ok=True)
        self.gpu = GPUCounters(mesh.device)
        self.writer: Any = None
        self.mlflow: Any = None
        self.registry: Any = None
        self.prometheus: Any = None
        self.gauges: dict[str, Any] = {}
        self.provider: Any = None
        self.tracer: Any = None
        self.path = self.root / ("metrics.jsonl" if mesh.rank == 0 else f"rank-{mesh.rank}.jsonl")
        # A crash may leave a partial JSON line. Keep it separate from the next complete event.
        if self.path.exists() and self.path.stat().st_size:
            with self.path.open("r+b") as stream:
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    stream.write(b"\n")
        plans = estimate_stages(cfg)
        self.plan = plans[mesh.pp.index]
        metadata = {
            "hardware": hardware(mesh.device).to_dict(),
            "device": str(mesh.device),
            "coordinate": asdict(mesh.coord),
            "rank": mesh.rank,
            "local_rank": mesh.local_rank,
            **provenance(),
            "created": time.time(),
            "restart_count": self.restart_count,
        }
        atomic_json(self.root / f"environment-{mesh.rank}.json", metadata)
        if mesh.rank:
            return
        atomic_json(self.root / "config.json", cfg.to_dict())
        atomic_json(
            self.root / "plan.json",
            {
                "parameters": cfg.model.parameters(),
                "memory": max(plans, key=lambda p: p.total).report(),
                "stages": [p.report() for p in plans],
            },
        )
        if cfg.run.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(self.root / "tensorboard"))
        if cfg.run.mlflow:
            import mlflow

            self.mlflow = mlflow
            mlflow.start_run(run_name=self.root.name)
            mlflow.log_params(
                {
                    f"{g}.{k}": str(v)
                    for g, section in cfg.to_dict().items()
                    for k, v in section.items()
                }
            )
        if cfg.run.prometheus_port:
            from prometheus_client import CollectorRegistry, start_http_server

            self.registry = CollectorRegistry()
            self.prometheus = start_http_server(
                cfg.run.prometheus_port, addr=cfg.run.prometheus_host, registry=self.registry
            )
        if cfg.run.otlp:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            self.provider = TracerProvider()
            self.provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=cfg.run.otlp))
            )
            self.tracer = self.provider.get_tracer("titantrain")

    def status(self, state: str, **attrs: Any) -> None:
        if not self.mesh.rank:
            atomic_json(self.root / "status.json", {"state": state, "time": time.time(), **attrs})

    def emit(self, record: dict[str, Any]) -> None:
        data = {
            **record,
            **self.gpu.sample(),
            "time": time.time(),
            "rank": self.mesh.rank,
            "restart_count": self.restart_count,
        }
        for key, value in data.items():
            if isinstance(value, float) and not math.isfinite(value):
                data[key] = None
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(data, allow_nan=False) + "\n")
        if self.mesh.rank:
            return
        step = data["step"]
        scalars = {
            k: v
            for k, v in data.items()
            if type(v) in (float, int) and k not in ("step", "time", "rank")
        }
        print(json.dumps(data, allow_nan=False), flush=True)
        if self.writer:
            for key, value in scalars.items():
                self.writer.add_scalar(key, value, step)
        if self.mlflow:
            self.mlflow.log_metrics(scalars, step=step)
        if self.registry is not None:
            from prometheus_client import Gauge

            for key, value in scalars.items():
                if key not in self.gauges:
                    self.gauges[key] = Gauge(f"titantrain_{key}", key, registry=self.registry)
                self.gauges[key].set(value)
        if self.tracer:
            with self.tracer.start_as_current_span(
                "train.step", start_time=int((data["time"] - data["step_seconds"]) * 1e9)
            ) as span:
                span.set_attributes(scalars)

    def close(self) -> None:
        self.gpu.close()
        if self.writer:
            self.writer.close()
        if self.mlflow:
            self.mlflow.end_run()
        if self.prometheus:
            server, thread = self.prometheus
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        if self.provider:
            self.provider.shutdown()


class Profiler:
    def __init__(self, cfg: Config, mesh: Mesh):
        self.remaining = cfg.run.profile_steps
        self.path = Path(cfg.run.output) / f"rank-{mesh.rank}.trace.json"
        self.session: Any = None
        if self.remaining:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if mesh.device.type == "cuda":
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            self.session = torch.profiler.profile(
                activities=activities, record_shapes=True, profile_memory=True, with_flops=True
            )
            self.session.start()
            self._token = recording.set(True)

    def step(self):
        if self.session:
            self.session.step()
            self.remaining -= 1
            if not self.remaining:
                self.close()

    def close(self):
        if self.session:
            session, self.session = self.session, None
            recording.reset(self._token)
            session.stop()
            session.export_chrome_trace(str(self.path))
