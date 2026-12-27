"""Build a portable, read-only console from explicitly selected run directories."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

from ..config import Config
from ..parallel.placement import coordinates
from .jobs import read_json, safe_path, tail
from .snapshots import checkpoint_summaries, profile_summary

# Opt in to each metric. Run files can also include sample IDs, paths, inputs and errors.
_METRICS = frozenset(
    [
        "step",
        "updates",
        "loss",
        "tokens",
        "valid_tokens",
        "lr",
        "grad_norm",
        "grad_buckets",
        "grad_buckets_in_backward",
        "graph_replays",
        "eager_microbatches",
        "loss_scale",
        "skipped",
        "step_seconds",
        "tokens_per_second",
        "validation_loss",
        "perplexity",
        "payload_bytes",
        "rank",
        "restart_count",
        "allocated",
        "reserved",
        "peak_allocated",
        "peak_reserved",
        "estimated_peak",
        "memory_error_fraction",
        "inactive_split_ratio",
        "gpu_util_pct",
        "power_w",
        "temperature_c",
        "data_seconds",
        "pp_wait_fraction",
        "pp_stream_wait_fraction",
        "pp_peak_buffers",
        "pp_simulated_idle",
        "time",
    ]
)
_STATES = ("completed", "interrupted", "running", "out_of_memory", "failed")


def _number(value: object) -> bool:
    return (type(value) is int and value.bit_length() <= 64) or (
        type(value) is float and math.isfinite(value)
    )


def _samples(path: Path, rank: int, limit: int) -> list[dict]:
    source = path / ("metrics.jsonl" if rank == 0 else f"rank-{rank}.jsonl")
    result = []
    for row in tail(source, limit):
        if row.get("rank", rank) != rank or not _number(row["step"]):
            continue
        item = {k: v for k, v in row.items() if k in _METRICS and (v is None or _number(v))}
        item.update(rank=rank, skipped=row.get("skipped") is True)
        result.append(item)
    return result


def _gpus(environment: dict) -> list[dict]:
    hardware = environment.get("hardware")
    devices = hardware.get("gpus") if isinstance(hardware, dict) else None
    result = []
    for gpu in devices if isinstance(devices, list) else []:
        if not isinstance(gpu, dict):
            continue
        cc = gpu.get("capability")
        name = gpu.get("name")
        if (
            isinstance(name, str)
            and len(name) <= 160
            and _number(gpu.get("index"))
            and _number(gpu.get("vram"))
            and isinstance(cc, list)
            and len(cc) == 2
            and all(_number(n) for n in cc)
        ):
            result.append({k: gpu[k] for k in ("index", "name", "capability", "vram")})
    return result


def _details(path: Path, cfg: Config, last: dict) -> dict:
    status = read_json(path / "status.json").get("state")
    env = read_json(path / "environment-0.json")
    info = read_json(path / "plan.json")
    memory = info.get("memory")
    estimate = memory.get("estimated_peak") if isinstance(memory, dict) else None
    stages = info.get("stages", [])
    result = {
        "name": path.name,
        "status": status if status in _STATES else "unknown",
        "created": env["created"] if _number(env.get("created")) else path.stat().st_mtime,
        "parameters": cfg.model.parameters(),
        "estimated_peak": estimate if _number(estimate) else None,
        "stage_estimates": [
            stage["estimated_peak"]
            for stage in stages
            if isinstance(stage, dict) and _number(stage.get("estimated_peak"))
        ]
        if isinstance(stages, list)
        else [],
        "target_steps": cfg.train.steps,
        "mode": cfg.train.mode,
        "device": cfg.train.device,
        "precision": cfg.train.precision,
        "batch": cfg.batch_size,
        "model": asdict(cfg.model),
        "parallel": {
            k: getattr(cfg.parallel, k) for k in ("dp", "tp", "pp", "zero", "sequence", "schedule")
        },
        "topology": [asdict(c) for c in coordinates(cfg.parallel)],
        "last": last,
        "managed": False,
        "checkpoints": checkpoint_summaries(path),
        "gpus": _gpus(env),
    }
    for key, pattern in (("revision", r"[a-fA-F0-9]{7,64}"), ("source_sha256", r"[a-fA-F0-9]{64}")):
        if isinstance(value := env.get(key), str) and re.fullmatch(pattern, value):
            result[key] = value
    return result


def _embed(value: object) -> str:
    """Keep embedded JSON inert even when metadata or notices contain HTML."""
    text = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return text.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")


def _write_run(dest: TextIO, path: Path, limit: int) -> None:
    config = read_json(path / "config.json")
    if not config:
        raise ValueError(f"missing run configuration for {path.name}")
    cfg = Config.from_dict(config)
    rows = _samples(path, 0, limit)
    if not rows:
        raise ValueError(f"no recorded rank zero steps for {path.name}")
    dest.write('{"details":' + _embed(_details(path, cfg, rows[-1])) + ',"workers":[')
    # Stream one worker at a time so peak Python memory does not scale with worker count.
    for rank in range(cfg.parallel.world_size):
        if rank:
            dest.write(",")
            rows = _samples(path, rank, limit)
        trace = profile_summary(path / f"rank-{rank}.profile.json")
        dest.write(_embed({"rows": rows, "trace": trace}))
    dest.write("]}")


def write_report(
    root: Path, names: list[str], ui: Path, output: Path, *, limit: int = 5000
) -> None:
    """Atomically publish one HTML file from trusted UI assets and recorded metrics."""
    if output.suffix.lower() != ".html":
        raise ValueError("report output must end in .html")
    if not names or len(names) != len(set(names)):
        raise ValueError("provide one or more distinct run names")
    if not 1 <= limit <= 20000:
        raise ValueError("report limit must be between 1 and 20000")
    paths = [safe_path(root, name) for name in names]
    bundle = ui / "report"
    script = (bundle / "report.js").read_text(encoding="utf-8")
    style = (bundle / "report.css").read_text(encoding="utf-8")
    if "</script" in script.lower() or "</style" in style.lower():
        raise ValueError("unsafe closing tag in report build")
    icon = "data:image/svg+xml;base64," + base64.b64encode((ui / "mark.svg").read_bytes()).decode()
    licenses = "\n\n".join(
        (bundle / name).read_text(encoding="utf-8")
        for name in ("NOTICE.txt", "THIRD_PARTY_LICENSES.md")
    )
    digest = base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode()
    csp = (
        f"default-src 'none'; script-src 'sha256-{digest}'; style-src 'unsafe-inline'; "
        "img-src data:; font-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        temporary = Path(folder) / "report.html"
        with temporary.open("w", encoding="utf-8", newline="\n") as stage:
            stage.write(
                '<!doctype html><html lang="en"><head><meta charset="UTF-8">'
                f'<meta http-equiv="Content-Security-Policy" content="{csp}">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                f'<link rel="icon" href="{icon}"><title>TitanTrain · Training report</title>'
                f'<style>{style}</style></head><body><div id="root"></div>'
                "<noscript>Enable JavaScript to inspect this offline report.</noscript>"
                '<script id="titantrain-report" type="application/json">'
                '{"icon":' + _embed(icon) + ',"licenses":' + _embed(licenses) + ',"runs":['
            )
            for index, path in enumerate(paths):
                if index:
                    stage.write(",")
                _write_run(stage, path, limit)
            stage.write("]}</script><script>" + script + "</script></body></html>\n")
        os.replace(temporary, output)
