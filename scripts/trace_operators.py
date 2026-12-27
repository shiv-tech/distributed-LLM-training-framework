"""Join NVTX range counts and correlated CUDA kernel summaries from Nsight Systems."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_rows(path: Path, required: set[str]) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"unexpected columns or timing units in {path.name}")
        return list(reader)


def summarize(fixtures: dict, host: list[dict], kernels: list[dict]) -> list[dict]:
    """Require the expected number of observed host ranges even for view-only gradients."""
    labels = {}
    repeats = fixtures["repeats"]
    if type(repeats) is not int or repeats < 1 or not fixtures["cases"]:
        raise ValueError("expected nonempty profile fixtures")
    for case in fixtures["cases"]:
        if not all(
            isinstance(case[k], str) and case[k].isidentifier() for k in ("backend", "operation")
        ) or case["phases"] not in (["forward"], ["forward", "backward"]):
            raise ValueError("invalid fixture name or phase list")
        for phase in case["phases"]:
            label = f"titantrain/{case['backend']}/{case['operation']}/{phase}"
            if label in labels:
                raise ValueError(f"duplicate fixture {label}")
            labels[label] = dict(
                backend=case["backend"],
                operation=case["operation"],
                phase=phase,
                calls=0,
                host_range_ns=0,
                kernel_launches=0,
                kernel_sum_ns=None,
            )

    for row in host:
        label = row["Range"].removeprefix(":")
        if not label.startswith("titantrain/"):
            continue
        if label not in labels or labels[label]["calls"]:
            raise ValueError(f"unexpected or duplicate NVTX range {label}")
        calls, duration = int(row["Instances"]), int(row["Total Time (ns)"])
        if calls != repeats or duration < 0:
            raise ValueError(f"incomplete NVTX range {label}")
        labels[label].update(calls=calls, host_range_ns=duration)

    for row in kernels:
        label = row["NVTX Range"].removeprefix(":")
        if not label.startswith("titantrain/"):
            continue
        count, duration = int(row["Kern Inst"]), int(row["Total Time (ns)"])
        if label not in labels or count < 1 or duration < 0:
            raise ValueError(f"invalid CUDA kernel group {label}")
        target = labels[label]
        target["kernel_launches"] += count
        target["kernel_sum_ns"] = (target["kernel_sum_ns"] or 0) + duration

    for label, entry in labels.items():
        if entry["calls"] != repeats:
            raise ValueError(f"missing NVTX range {label}")
        # A one-row or one-column transpose can already be contiguous.
        view = (
            entry["backend"] == "torch"
            and entry["operation"] == "transpose"
            and (fixtures.get("rows") == 1 or fixtures.get("width") == 1)
        )
        if entry["phase"] == "forward" and not view and entry["kernel_launches"] < repeats:
            raise ValueError(f"missing CUDA kernel launches in {label}")
    return list(labels.values())


def report(root: Path) -> Path:
    fixtures = json.loads((root / "fixtures.json").read_bytes())
    host = read_rows(root / "summary_nvtx_sum.csv", {"Range", "Instances", "Total Time (ns)"})
    kernels = read_rows(
        root / "summary_nvtx_kern_sum.csv", {"NVTX Range", "Kern Inst", "Total Time (ns)"}
    )
    rows = summarize(fixtures, host, kernels)
    output = root / "operator-profile.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(report(parser.parse_args().directory))
