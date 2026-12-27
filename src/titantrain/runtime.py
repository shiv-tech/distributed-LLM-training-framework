"""Device-aware metadata, explicit lifetimes, transfers and CUDA execution helpers."""

from __future__ import annotations

import math
import os
import pickle
import platform
import re
import shutil
import subprocess
import threading
import weakref
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    stride: tuple[int, ...] | None = None

    def __post_init__(self):
        if any(n < 0 for n in self.shape) or (
            self.stride is not None and len(self.stride) != len(self.shape)
        ):
            raise ValueError("invalid tensor shape or strides")

    @classmethod
    def of(cls, x: Tensor) -> TensorSpec:
        return cls(tuple(x.shape), x.dtype, x.device, tuple(x.stride()))

    @property
    def bytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize

    def check(self, x: Tensor) -> None:
        if (
            self.shape != tuple(x.shape)
            or self.dtype != x.dtype
            or self.device != x.device
            or (self.stride is not None and self.stride != tuple(x.stride()))
        ):
            raise ValueError(f"expected {self}, got {self.of(x)}")

    def partition(self, degree: int, axis: int) -> TensorSpec:
        shape = list(self.shape)
        if degree < 1 or shape[axis] % degree:
            raise ValueError("partition must be even")
        shape[axis] //= degree
        return TensorSpec(tuple(shape), self.dtype, self.device)


def storage_dtype(name: str, device: torch.device, *, strict: bool = False) -> torch.dtype:
    """Storage/cast experiments only. The trainer has a separate, strict AMP policy."""
    if name not in {"fp32", "fp16", "bf16", "int8", "fp8"}:
        raise ValueError("unknown dtype")
    if name == "fp8":
        if device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 9):
            return torch.float8_e4m3fn
    elif (
        name == "bf16"
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) < (8, 0)
    ):
        pass
    else:
        return {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "int8": torch.int8,
        }[name]
    if strict:
        raise ValueError(f"unsupported dtype {name} on {device}")
    return torch.float32


class LifetimeTracker:
    """Track logical live bytes. Views are intentionally counted as independent tensor objects."""

    def __init__(self):
        self.live = self.peak = 0

    def track(self, x: Tensor) -> Tensor:
        amount = TensorSpec.of(x).bytes
        self.live += amount
        self.peak = max(self.live, self.peak)
        weakref.finalize(x, self._release, amount)
        return x

    def _release(self, n: int) -> None:
        self.live -= n


class Workspace:
    """Bounded scratch cache. A CUDA block is recycled only after its release event."""

    def __init__(self, capacity: int):
        if capacity < 0:
            raise ValueError("negative workspace capacity")
        self.capacity, self.cached, self.active, self.peak = capacity, 0, 0, 0
        self.free: dict[TensorSpec, list[tuple[Tensor, torch.cuda.Event | None]]] = defaultdict(
            list
        )

    @contextmanager
    def lease(self, spec: TensorSpec) -> Iterator[Tensor]:
        if spec.stride is not None and any(s < 0 for s in spec.stride):
            raise ValueError("negative stride")
        if self.free[spec]:
            x, event = self.free[spec].pop()
            self.cached -= spec.bytes
            if event is not None:
                torch.cuda.current_stream(x.device).wait_event(event)
        else:
            x = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            spec.check(x)
        self.active += spec.bytes
        self.peak = max(self.peak, self.active)
        try:
            yield x
        finally:
            self.active -= spec.bytes
            if x.is_cuda:
                x.record_stream(torch.cuda.current_stream(x.device))
            if self.cached + spec.bytes <= self.capacity:
                event = torch.cuda.current_stream(x.device).record_event() if x.is_cuda else None
                self.free[spec].append((x.detach(), event))
                self.cached += spec.bytes

    def clear(self) -> None:
        self.free.clear()
        self.cached = 0


@dataclass
class Transfer:
    result: Tensor
    source: Tensor
    ready: torch.cuda.Event | None

    def wait(self) -> Tensor:
        if self.ready is not None:
            if self.result.is_cuda:
                stream = torch.cuda.current_stream(self.result.device)
                stream.wait_event(self.ready)
                self.result.record_stream(stream)
            else:
                self.ready.synchronize()
        return self.result


class CopyEngine:
    def __init__(self):
        self.streams: dict[torch.device, torch.cuda.Stream] = {}

    def submit(self, x: Tensor, target: torch.device) -> Transfer:
        if not x.is_cuda and target.type == "cpu":
            return Transfer(x.clone(), x, None)
        device = x.device if x.is_cuda else target
        if device not in self.streams:
            self.streams[device] = torch.cuda.Stream(device=device)
        stream = self.streams[device]
        if not x.is_cuda and not x.is_pinned():
            x = x.pin_memory()
        if x.is_cuda:
            stream.wait_stream(torch.cuda.current_stream(x.device))
            x.record_stream(stream)
        with torch.cuda.stream(stream):
            if target.type == "cpu":
                out = torch.empty_like(x, device="cpu", pin_memory=True)
                out.copy_(x, non_blocking=True)
            else:
                out = x.to(target, non_blocking=True, copy=True)
            ready = stream.record_event()
        return Transfer(out, x, ready)


class CudaReplay:
    """Capture a pure static-shape CUDA inference callable. Replay returns an owned copy."""

    @torch.no_grad()
    def __init__(self, fn: Callable[..., Tensor], *args: Tensor):
        if not args or not all(x.is_cuda and x.device == args[0].device for x in args):
            raise ValueError("capture requires one CUDA device")
        self.specs = [TensorSpec.of(x) for x in args]
        self.inputs = [x.detach().clone() for x in args]
        self.device = args[0].device
        self.lock = threading.Lock()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            self.graph = torch.cuda.CUDAGraph()
            for _ in range(3):
                fn(*self.inputs)
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = fn(*self.inputs)
            if not isinstance(self.output, Tensor) or self.output.device != self.device:
                raise ValueError("capture must return a tensor on the input device")
            self.last = stream.record_event()

    @torch.no_grad()
    def __call__(self, *args: Tensor) -> Tensor:
        with self.lock, torch.cuda.device(self.device):
            for spec, value in zip(self.specs, args, strict=True):
                spec.check(value)
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self.last)
            for static, value in zip(self.inputs, args, strict=True):
                static.copy_(value)
                static.record_stream(stream)
            self.graph.replay()
            result = self.output.clone()
            self.output.record_stream(stream)
            # A later caller on another stream must not overwrite a static input or
            # output before the previous replay and its owned result copy have finished.
            self.last = stream.record_event()
            return result


def memory_stats(device: torch.device) -> dict[str, int | float]:
    if device.type != "cuda":
        return {}
    stats = torch.cuda.memory_stats(device)
    reserved = torch.cuda.memory_reserved(device)
    return {
        "allocated": torch.cuda.memory_allocated(device),
        "reserved": reserved,
        "peak_allocated": torch.cuda.max_memory_allocated(device),
        "peak_reserved": torch.cuda.max_memory_reserved(device),
        "inactive_split_ratio": stats.get("inactive_split_bytes.all.current", 0) / max(reserved, 1),
    }


def oom_report(device: torch.device, directory: Path) -> Path:
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / f"oom-{os.getpid()}.txt"
    if device.type == "cuda":
        path.write_text(torch.cuda.memory_summary(device), encoding="utf-8")
        with path.with_suffix(".pickle").open("wb") as f:
            pickle.dump(torch.cuda.memory_snapshot(), f)
    else:
        path.write_text(
            "CPU allocation failed. Reduce global batch, context or width.", encoding="utf-8"
        )
    return path


def _command(args: list[str]) -> str | None:
    if not shutil.which(args[0]):
        return None
    try:
        result = subprocess.run(args, text=True, capture_output=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


@dataclass(frozen=True)
class Hardware:
    host: str
    system: str
    python: str
    torch: str
    cuda_runtime: str | None
    gpus: list[dict[str, Any]]
    topology: str | None
    rdma_devices: list[str] | None
    interfaces: dict[str, str] | None
    tools: dict[str, bool]
    gpu_links: dict[str, str] | None
    rdma_ports: dict[str, dict[str, str]] | None
    nvswitch_devices: list[str] | None
    pci_inventory: str | None
    nccl: str | None

    def to_dict(self):
        return asdict(self)


def gpu_links(table: str | None) -> dict[str, str] | None:
    """Parse reported GPU pairs in nvidia-smi topo -m without inferring fabric details."""
    if not table:
        return None
    columns: list[str] = []
    links = {}
    table = re.sub(r"\x1b\[[0-9;]*m", "", table)
    for line in table.splitlines():
        parts = line.split()
        if not parts or not re.fullmatch(r"GPU\d+", parts[0]):
            continue
        if not columns:
            columns = [s for s in parts if re.fullmatch(r"GPU\d+", s)]
            continue
        if parts[0] not in columns:
            continue
        for target, link in zip(columns, parts[1:], strict=False):
            if columns.index(target) > columns.index(parts[0]) and re.fullmatch(
                r"NV\d+|PIX|PXB|PHB|NODE|SYS|SOC", link
            ):
                links[f"{parts[0]}-{target}"] = link
    return links or None


def rdma_ports(root: Path) -> dict[str, dict[str, str]] | None:
    """Read kernel-reported port state and link layer, including RoCE-capable interfaces."""
    ports = {}
    for port in root.glob("*/ports/*"):
        entry = {}
        for key in ("state", "rate", "link_layer"):
            try:
                entry[key] = (port / key).read_text().strip()
            except OSError:
                continue
        if entry:
            ports[f"{port.parent.parent.name}/{port.name}"] = entry
    return ports or None


def hardware(active: torch.device | None = None) -> Hardware:
    """Inventory all devices for doctor, or only the worker's CUDA context during training."""
    gpus = []
    if active is None:
        indices = list(range(torch.cuda.device_count()))
    elif active.type == "cuda":
        indices = [active.index if active.index is not None else torch.cuda.current_device()]
    else:
        indices = []
    for i in indices:
        prop = torch.cuda.get_device_properties(i)
        gpus.append(
            {
                "index": i,
                "name": prop.name,
                "vram": prop.total_memory,
                "free": torch.cuda.mem_get_info(i)[0],
                "capability": [prop.major, prop.minor],
                "multiprocessors": prop.multi_processor_count,
                "uuid": str(prop.uuid) if hasattr(prop, "uuid") else None,
            }
        )
    rdma = Path("/sys/class/infiniband")
    net = Path("/sys/class/net")
    interfaces = {}
    if net.exists():
        for nic in net.iterdir():
            try:
                code = (nic / "type").read_text().strip()
                interfaces[nic.name] = {"1": "Ethernet", "32": "InfiniBand", "772": "loopback"}.get(
                    code, code
                )
            except OSError:
                continue
    inspect_gpu = active is None or active.type == "cuda"
    topo = _command(["nvidia-smi", "topo", "-m"]) if inspect_gpu else None
    nccl = None
    if indices and torch.distributed.is_nccl_available():
        with suppress(AttributeError, RuntimeError):
            nccl = str(torch.cuda.nccl.version())
    return Hardware(
        platform.node(),
        platform.platform(),
        platform.python_version(),
        str(torch.__version__),
        torch.version.cuda,
        gpus,
        topo,
        sorted(p.name for p in rdma.iterdir()) if rdma.exists() else None,
        interfaces or None,
        {
            tool: shutil.which(tool) is not None
            for tool in ("nvcc", "nsys", "ncu", "dcgmi", "nvidia-smi", "mpirun", "ibstat")
        },
        gpu_links(topo),
        rdma_ports(rdma),
        sorted(p.name for p in Path("/dev").glob("nvidia-nvswitch[0-9]*")) or None,
        _command(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,driver_version,pci.bus_id,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv",
            ]
        )
        if inspect_gpu
        else None,
        nccl,
    )
