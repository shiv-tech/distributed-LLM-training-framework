"""Contract tests for the operator profiling and NVTX export tools."""

import csv
import json
import runpy
from pathlib import Path

import pytest
import torch

from titantrain.benchmark import case
from titantrain.kernels.native import SUPPORTED
from titantrain.kernels.reference import OPS

ROOT = Path(__file__).resolve().parents[1]
DRIVER = runpy.run_path(str(ROOT / "scripts/profile_operators.py"))
READER = runpy.run_path(str(ROOT / "scripts/trace_operators.py"))


def test_fixtures_and_upstream_gradients():
    operations = DRIVER["operations"]
    assert set(operations("native")) == SUPPORTED
    assert set(operations("triton")) == set(operations("torch")) == set(OPS)
    assert operations("cutlass") == operations("cublaslt") == ["matmul"]
    with pytest.raises(ValueError, match="unknown"):
        operations("unknown")
    for name in OPS:
        inputs, options = case(name, torch.device("cpu"), torch.float32, 7, 10)
        variables = [x.requires_grad_() for x in inputs if x.is_floating_point()]
        result, *grads = DRIVER["execute"]("torch", name, inputs, options)
        torch.testing.assert_close(result, OPS[name](*inputs, **options))
        for g, x in zip(grads, variables, strict=True):
            assert g.shape == x.shape and g.isfinite().all()
            assert x.grad is None


def test_trace_join_and_incomplete_capture(tmp_path):
    # Unit-test inputs for parser arithmetic only.
    path = tmp_path / "fixtures.json"
    path.write_text(
        json.dumps(
            {
                "repeats": 2,
                "cases": [
                    {"backend": "native", "operation": "add", "phases": ["forward", "backward"]}
                ],
            }
        )
    )
    host = tmp_path / "summary_nvtx_sum.csv"
    host.write_text(
        "Range,Instances,Total Time (ns)\n"
        ":titantrain/native/add/forward,2,30\n"
        ":titantrain/native/add/backward,2,20\n"
        "unrelated,8,8000\n"
    )
    kernels = tmp_path / "summary_nvtx_kern_sum.csv"
    first = "NVTX Range,Kern Inst,Total Time (ns)\n"
    kernels.write_text(
        first + ":titantrain/native/add/forward,1,2\n:titantrain/native/add/forward,1,3\n"
    )
    export = READER["report"]
    with export(tmp_path).open(newline="") as file:
        a, b = csv.DictReader(file)
    assert (a["calls"], a["kernel_launches"], a["kernel_sum_ns"]) == ("2", "2", "5")
    assert b["kernel_launches"] == "0" and b["kernel_sum_ns"] == ""
    assert "unrelated" not in (tmp_path / "operator-profile.csv").read_text()
    kernels.write_text("NVTX Range,Kern Inst,Total Time (us)\n")
    with pytest.raises(ValueError, match="units"):
        export(tmp_path)
    kernels.write_text(first)
    with pytest.raises(ValueError, match="missing CUDA"):
        export(tmp_path)
    host.write_text("Range,Instances,Total Time (ns)\n")
    with pytest.raises(ValueError, match="missing NVTX"):
        export(tmp_path)
    with host.open("a") as f:
        f.write("titantrain/native/add/forward,1,10\n")
    with pytest.raises(ValueError, match="incomplete"):
        export(tmp_path)


def test_view_range_and_manifest_validation():
    meta = {
        "repeats": 1,
        "rows": 1,
        "width": 9,
        "cases": [{"backend": "torch", "operation": "transpose", "phases": ["forward"]}],
    }
    host = [
        {"Range": "titantrain/torch/transpose/forward", "Instances": "1", "Total Time (ns)": "4"}
    ]
    summary = READER["summarize"]
    assert summary(meta, host, [])[0]["kernel_sum_ns"] is None
    with pytest.raises(ValueError, match="missing CUDA"):
        summary(meta | {"rows": 2}, host, [])
    with pytest.raises(ValueError, match="duplicate"):
        summary(meta, host + host, [])
    meta["cases"][0]["operation"] = "=A1"
    with pytest.raises(ValueError, match="invalid fixture"):
        summary(meta, host, [])


def test_operator_profile_record():
    path = ROOT / "docs/results/nsys-operators.csv"
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    expected = {
        (backend, op, phase)
        for backend in DRIVER["BACKENDS"]
        for op in DRIVER["operations"](backend)
        for phase in (("forward",) if backend in DRIVER["LIBRARIES"] else ("forward", "backward"))
    }
    meta = json.loads((path.parent / "nsys-fixtures.json").read_bytes())
    assert (meta["repeats"], meta["dtype"], meta["rows"], meta["width"]) == (3, "fp32", 37, 58)
    assert len(meta["cases"]) == len({(b, op) for b, op, _ in expected}) == 62
    assert {
        (m["backend"], m["operation"], phase) for m in meta["cases"] for phase in m["phases"]
    } == expected
    for fixture in meta["cases"]:
        tensors, _ = case(
            fixture["operation"], torch.device("cpu"), torch.float32, meta["rows"], meta["width"]
        )
        assert [list(x.shape) for x in tensors] == fixture["shapes"]
    assert len(rows) == len(expected) == 122
    assert sum(int(r["kernel_launches"]) for r in rows) == 948
    assert sum(int(r["kernel_sum_ns"] or 0) for r in rows) == 4_409_213
    assert {(r["backend"], r["operation"], r["phase"]) for r in rows} == expected
    for r in rows:
        assert int(r["calls"]) == 3 and int(r["host_range_ns"]) > 0
        if r["kernel_launches"] == "0":
            assert r["phase"] == "backward" and not r["kernel_sum_ns"]
        else:
            assert int(r["kernel_launches"]) >= 3 and int(r["kernel_sum_ns"]) > 0
    doc = (ROOT / "docs/validation.md").read_text(encoding="utf-8")
    for backend in DRIVER["BACKENDS"]:
        subset = [r for r in rows if r["backend"] == backend]
        ops = len(DRIVER["operations"](backend))
        calls = sum(int(r["calls"]) for r in subset)
        launches = sum(int(r["kernel_launches"]) for r in subset)
        empty = sum(1 for r in subset if not r["kernel_sum_ns"])
        assert f"| `{backend}` | {ops} | {calls} | {launches} | {empty} |" in doc
