"""Trace reports account for nested CPU ops and concurrent streams within one device."""

import gzip
import json

import pytest

from titantrain.cli import main
from titantrain.monitor.trace import summarize


def complete(cat, start, duration, device=0, name="private input", tid=0):
    return {
        "cat": cat,
        "ph": "X",
        "ts": start,
        "dur": duration,
        "args": {"device": device, "private": True},
        "tid": tid,
        "name": name,
    }


def test_trace_unions_and_overlap(tmp_path):
    events = [
        complete("cpu_op", 0, 12),
        complete("cpu_op", 2, 4),
        complete("cpu_op", 16, 4, tid=2),
        complete("kernel", 1, 10, name="private compute"),
        complete("kernel", 3, 4, tid=1),
        complete("kernel", 5, 7, name="ncclDevKernel_AllReduce", tid=2),
        complete("gpu_memcpy", 14, 2),
        complete("gpu_memset", 7, 1),
        complete("kernel", 1, 2, device=1),
        complete("cuda_runtime", 1, 9),
        complete("user_annotation", 1, 8, name="titantrain.backward"),
        complete("user_annotation", 15, 2, name="titantrain.cuda_graph"),
        complete("user_annotation", 0, 9, name="titantrain.private"),
        {"ph": "M", "name": "process_name", "args": {"name": "private"}},
    ]
    report = summarize(list(reversed(events)))
    assert report["type"] == "profile" and "private" not in json.dumps(report)
    assert report["cpu_ops"] == {"events": 3, "sum_us": 20, "active_us": 16, "span_us": 20}
    assert report["regions"]["backward"]["active_us"] == 8
    assert report["regions"]["cuda_graph"]["active_us"] == 2
    first, second = report["devices"]
    assert first["device"] == 0 and second["device"] == 1
    assert first["activity"] == {"events": 5, "sum_us": 24, "active_us": 13, "span_us": 15}
    assert first["compute"]["active_us"] == 10
    assert first["nccl"]["active_us"] == 7
    assert first["compute_nccl_overlap_us"] == 6
    assert first["nccl_overlap_fraction"] == pytest.approx(6 / 7)
    assert second["nccl_overlap_fraction"] is None
    assert second["activity"]["span_us"] == 2
    path = tmp_path / "profile.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as file:
        json.dump({"traceEvents": events}, file)
    out = tmp_path / "out.json"
    main(["trace", str(path), "--out", str(out)])
    assert json.loads(out.read_bytes()) == report
    main(["trace", str(path), "--out", str(out), "--top", "1"])
    top = json.loads(out.read_bytes())["devices"][0]["top_kernels"]
    assert top == [{"name": "private compute", "events": 1, "sum_us": 10}]
    with pytest.raises(SystemExit):
        main(["trace", str(path), "--out", str(path)])


def test_cpu_trace_without_device_and_unnamed_gpu_tracks():
    report = summarize([complete("cpu_op", 0, 2)])
    assert report["devices"] == []
    events = [complete("kernel", 0, 5), complete("kernel", 4, 6, name="ncclKernel_Test")]
    for pid, event in enumerate(events, start=222222):
        del event["args"]["device"]
        event["pid"] = pid
    report = summarize(events)
    assert len(report["devices"]) == 2
    assert "222222" not in json.dumps(report)
    assert all(d["device"] is None and d["compute_nccl_overlap_us"] == 0 for d in report["devices"])


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [{"ph": "i", "cat": "gpu_memcpy"}],
        [complete("kernel", 1, -1)],
        [complete("cpu_op", float("nan"), 1)],
        [complete("cpu_op", 1, float("inf"))],
        [complete("kernel", 1, "2")],
    ],
)
def test_invalid_or_empty_traces(bad):
    with pytest.raises(ValueError):
        summarize(bad)
