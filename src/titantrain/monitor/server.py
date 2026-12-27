"""Optional FastAPI app. Operations select trusted TOML profiles, never command strings."""

from __future__ import annotations

import os
import secrets
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from ..config import Config
from ..parallel.placement import coordinates
from ..parallel.schedule import plan
from .jobs import SAFE_NAME, JobManager, read_json, safe_path, tail
from .trace import REGIONS


class _Numeric(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, extra="ignore")


class _Activity(_Numeric):
    events: int = Field(ge=0)
    active_us: float = Field(ge=0)
    sum_us: float = Field(ge=0)
    span_us: float = Field(ge=0)


class _Device(_Numeric):
    device: int | None
    activity: _Activity
    compute: _Activity
    nccl: _Activity
    transfers: _Activity = Field(alias="copy")
    memset: _Activity
    compute_nccl_overlap_us: float = Field(ge=0)
    nccl_overlap_fraction: float | None = Field(ge=0, le=1)


class _Profile(_Numeric):
    type: Literal["profile"]
    cpu_ops: _Activity
    regions: dict[str, _Activity]
    devices: list[_Device]


def _profile(path: Path) -> dict | None:
    """Only serve bounded numeric summaries, never parse a raw trace on a web request."""
    if path.is_symlink() or not path.is_file():
        return None
    try:
        if path.stat().st_size > 256 * 1024:
            return None
        report = _Profile.model_validate(read_json(path))
    except (ValueError, OSError, RecursionError):
        return None
    report.regions = {name: row for name, row in report.regions.items() if name in REGIONS}
    return report.model_dump(by_alias=True)


class Launch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: str = Field(min_length=1, max_length=96)
    resume: str | None = None


def create_app(root: Path, ui: Path | None = None) -> FastAPI:
    root = root.resolve()
    profiles = os.getenv("TITANTRAIN_PROFILES")
    admin = os.getenv("TITANTRAIN_ADMIN_TOKEN")
    reader = os.getenv("TITANTRAIN_READ_TOKEN")
    # A read-only console works against a read-only volume without a job database.
    jobs = None
    if profiles and admin:
        jobs = JobManager(
            root,
            Path(profiles),
            os.getenv("TITANTRAIN_DSN"),
            int(os.getenv("TITANTRAIN_LOCAL_SLOTS", "1")),
        )

    def authorize(expected: str | None, authorization: str | None) -> bool:
        return bool(
            expected
            and authorization
            and secrets.compare_digest(authorization.encode(), f"Bearer {expected}".encode())
        )

    def read(authorization: Annotated[str | None, Header()] = None):
        if reader and not (authorize(reader, authorization) or authorize(admin, authorization)):
            raise HTTPException(401, "read authorization required")

    def write(authorization: Annotated[str | None, Header()] = None):
        if not admin or not profiles:
            raise HTTPException(403, "job control is disabled")
        if not authorize(admin, authorization):
            raise HTTPException(401, "operator authorization required")

    app = FastAPI(title="TitanTrain control plane", version="1")
    app.state.jobs = jobs
    protected = [Depends(read)]

    def directory(name: str) -> Path:
        try:
            path = safe_path(root, name)
        except ValueError as exc:
            raise HTTPException(404, "run not found") from exc
        if not path.is_dir():
            raise HTTPException(404, "run not found")
        return path

    def summary(path: Path):
        data = read_json(path / "config.json")
        status = read_json(path / "status.json")
        env = read_json(path / "environment-0.json")
        info = read_json(path / "plan.json")
        last = tail(path / "metrics.jsonl", 1)
        row = jobs.registry.get(path.name) if jobs else None
        train = data.get("train", {})
        return {
            "name": path.name,
            "status": status.get("state", "unknown"),
            "created": env.get("created", path.stat().st_mtime),
            "target_steps": train.get("steps"),
            "precision": train.get("precision"),
            "model": data.get("model", {}),
            "parallel": data.get("parallel", {}),
            "parameters": info.get("parameters"),
            "estimated_peak": info.get("memory", {}).get("estimated_peak"),
            "gpus": env.get("hardware", {}).get("gpus", []),
            "revision": env.get("revision"),
            "source_sha256": env.get("source_sha256"),
            "managed": row is not None,
            "profile": row[0] if row else None,
            "job_state": row[1] if row else None,
            "last": last[-1] if last else None,
        }

    @app.get("/healthz")
    def health():
        return {"ok": True}

    @app.get("/api/runs", dependencies=protected)
    def runs():
        if not root.is_dir():
            return []
        items = [
            summary(path)
            for path in root.iterdir()
            if path.is_dir()
            and not path.is_symlink()
            and SAFE_NAME.fullmatch(path.name)
            and (path / "status.json").is_file()
        ]
        return sorted(items, key=lambda item: item["created"], reverse=True)

    @app.get("/api/runs/{name}", dependencies=protected)
    def details(name: str, rank: int = Query(0, ge=0, le=1000000)):
        path = directory(name)
        result = summary(path)
        result["trace"] = _profile(path / f"rank-{rank}.profile.json")
        config = read_json(path / "config.json")
        if config:
            cfg = Config.from_dict(config)
            result.update(
                topology=[asdict(c) for c in coordinates(cfg.parallel)],
                stage_estimates=[
                    p.get("estimated_peak")
                    for p in read_json(path / "plan.json").get("stages", [])
                    if isinstance(p, dict)
                ],
                batch=cfg.batch_size,
                mode=cfg.train.mode,
                device=cfg.train.device,
            )
        checkpoints = []
        for file in sorted((path / "checkpoints").glob("step-*/manifest.json"), reverse=True):
            if file.parent.is_symlink() or file.parent.parent.is_symlink():
                continue
            record = read_json(file)
            shards = record.get("shards")
            if (
                record.get("tag") == file.parent.name
                and isinstance(shards, list)
                and shards
                and all(
                    isinstance(e, dict) and type(e.get("size")) is int and e["size"] > 0
                    for e in shards
                )
            ):
                checkpoints.append(
                    {
                        "tag": record["tag"],
                        "shards": len(shards),
                        "bytes": sum(e["size"] for e in shards),
                    }
                )
        return {**result, "checkpoints": checkpoints}

    @app.get("/api/runs/{name}/metrics", dependencies=protected)
    def metrics(
        name: str, limit: int = Query(1024, ge=1, le=20000), rank: int = Query(0, ge=0, le=1000000)
    ):
        file = "metrics.jsonl" if not rank else f"rank-{rank}.jsonl"
        return tail(directory(name) / file, limit)

    @app.get("/api/schedule", dependencies=protected)
    def schedule(
        pp: int = Query(4, ge=1, le=32),
        microbatches: int = Query(8, ge=1, le=128),
        algorithm: str = "1f1b",
        chunks: int = Query(1, ge=1, le=4),
    ):
        try:
            result = plan(pp, microbatches, algorithm, chunks)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {
            "simulated": True,
            "idle": result.bubble,
            "ticks": result.ticks,
            "buffers": [result.peak_buffers(i) for i in range(pp)],
        }

    @app.get("/api/profiles", dependencies=protected)
    def choices():
        return sorted(jobs.profiles) if jobs else []

    @app.post("/api/jobs", dependencies=[Depends(write)], status_code=202)
    def start(request: Launch):
        assert jobs is not None
        try:
            return {"name": jobs.launch(request.profile, request.resume)}
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/jobs/{name}/stop", dependencies=[Depends(write)], status_code=202)
    def stop(name: str):
        assert jobs is not None
        try:
            jobs.stop(name)
            return {"state": "stopping"}
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    if ui is not None:
        app.mount("/", StaticFiles(directory=ui, html=True), name="dashboard")
    return app
