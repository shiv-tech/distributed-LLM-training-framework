"""Bounded read-only projections shared by the run API and portable reports."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .files import CHECKPOINT_TAG
from .jobs import read_json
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


def profile_summary(path: Path) -> dict | None:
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


def checkpoint_summaries(path: Path) -> list[dict]:
    """Describe published manifests. Full shard verification belongs to 'verify'."""
    checkpoints = []
    for file in sorted((path / "checkpoints").glob("step-*/manifest.json"), reverse=True):
        if file.parent.is_symlink() or file.parent.parent.is_symlink():
            continue
        record = read_json(file)
        shards = record.get("shards")
        if (
            CHECKPOINT_TAG.fullmatch(file.parent.name)
            and record.get("tag") == file.parent.name
            and isinstance(shards, list)
            and shards
            and all(
                isinstance(e, dict) and type(e.get("size")) is int and e["size"] > 0 for e in shards
            )
        ):
            checkpoints.append(
                {
                    "tag": record["tag"],
                    "shards": len(shards),
                    "bytes": sum(e["size"] for e in shards),
                }
            )
    return checkpoints
