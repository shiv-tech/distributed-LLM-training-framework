"""Publication and traceability contracts independent of available accelerators."""

import csv
import json
import re
import runpy
import subprocess
from pathlib import Path

import pytest

from titantrain import provenance
from titantrain.config import PRESETS, Config, preset
from titantrain.kernels.reference import OPS

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "docs" / "results"


def test_recorded_runs_and_hybrid_evidence():
    recordings = ROOT / "examples" / "recordings"
    expected = {
        "text-cpu": (1, 250, 97893),
        "hybrid-cpu": (8, 6, 2752),
        "reference-cpu": (1, 6, 2752),
        "gpu-profile": (1, 4, 1024),
        "native-gpu": (1, 4, 4096),
        "gloo": (2, 4, 896),
    }

    def read(path):
        return [json.loads(line) for line in path.read_bytes().splitlines()]

    for name, (workers, steps, tokens) in expected.items():
        run = recordings / name
        cfg = Config.load(run / "config.json")
        assert cfg.parallel.world_size == workers and cfg.run.output == "runs/" + name
        assert not (cfg.parallel.nvme_dir or cfg.run.s3 or cfg.run.otlp or cfg.train.weights)
        assert json.loads((run / "plan.json").read_bytes())["parameters"] == cfg.model.parameters()
        hardware = json.loads((run / "environment-0.json").read_bytes())["hardware"]
        assert set(hardware) <= {"system", "python", "torch", "cuda_runtime", "nccl", "gpus"}
        assert all(set(gpu) <= {"index", "name", "vram", "capability"} for gpu in hardware["gpus"])
        status = json.loads((run / "status.json").read_bytes())
        assert status["state"] == "completed" and status["tokens"] == tokens
        for worker in range(workers):
            rows = read(run / ("metrics.jsonl" if not worker else f"rank-{worker}.jsonl"))
            assert [row["step"] for row in rows] == list(range(1, steps + 1))
            assert all(row["rank"] == worker and not row["skipped"] for row in rows)
            assert all(
                value is None or type(value) in (bool, int, float)
                for row in rows
                for value in row.values()
            )
            assert sum(row["valid_tokens"] for row in rows) == rows[-1]["tokens"] == tokens
            if name == "hybrid-cpu":
                assert all(
                    row["grad_buckets"] == row["grad_buckets_in_backward"] == 9 for row in rows
                )
    a = read(recordings / "hybrid-cpu" / "metrics.jsonl")
    b = read(recordings / "reference-cpu" / "metrics.jsonl")
    assert [v["cursor"] for v in a] == [v["cursor"] for v in b] == [15, 30, 43, 58, 73, 86]
    assert max(abs(x["loss"] - y["loss"]) for x, y in zip(a, b, strict=True)) < 5e-7
    assert max(abs(x["grad_norm"] - y["grad_norm"]) for x, y in zip(a, b, strict=True)) < 1.5e-5
    assert [x.get("validation_loss") for x in a] == [y.get("validation_loss") for y in b]
    result = json.loads((REPORTS / "hybrid-parity.json").read_bytes())
    assert result["matched"] and result["world_size"] == 8 and result["tokens"] == a[-1]["tokens"]
    assert result["parameters"] == 967808 and result["weights"]["tensors"] == 156
    assert result["moments"]["tensors"] == 312
    for key in ("weights", "moments"):
        assert result[key]["outside_tolerance"] == 0 and result[key]["elements"] == 2527744
        assert result[key]["rmse"] <= result[key]["max_abs_error"] <= result["atol"]


def test_package_provenance(tmp_path, monkeypatch):
    # A wheel's working directory can be another project's repository.
    monkeypatch.delenv("TITANTRAIN_REVISION", raising=False)
    source = tmp_path / "src" / "titantrain"
    source.mkdir(parents=True)
    caller = tmp_path / "unrelated"
    (caller / ".git").mkdir(parents=True)
    monkeypatch.chdir(caller)
    monkeypatch.setattr(provenance, "PACKAGE", source)
    assert provenance.source_digest() is None
    assert provenance.revision() is None
    package = source / "__init__.py"
    package.write_bytes(b"x = 1\r\n")
    initial = provenance.source_digest()
    assert initial and len(initial) == 64
    package.write_bytes(b"x = 1\n")
    assert provenance.source_digest() == initial
    package.write_bytes(b"x = 2\n")
    assert provenance.source_digest() != initial
    (tmp_path / ".git").mkdir()
    monkeypatch.setenv("GIT_DIR", str(caller / ".git"))

    def fake_git(command, **options):
        assert command[:3] == ["git", "-C", str(tmp_path)]
        assert "GIT_DIR" not in options["env"]
        return "1" * 40 + "\n"

    monkeypatch.setattr(subprocess, "check_output", fake_git)
    assert provenance.revision() == "1" * 40
    monkeypatch.setattr(provenance, "PACKAGE", tmp_path / "site-packages" / "titantrain")
    assert provenance.revision() is None
    monkeypatch.setenv("TITANTRAIN_REVISION", "container-revision")
    assert provenance.provenance()["revision"] == "container-revision"


def test_measurement_export(tmp_path):
    summarize = runpy.run_path(str(ROOT / "scripts/share_measurements.py"))["summarize"]
    source = tmp_path / "bench.json"
    bench = json.loads((REPORTS / "comm.json").read_bytes())
    original = json.loads(json.dumps(bench))
    bench["hardware"].update(hostname="private", devices=["private"])
    bench["samples"][0]["workdir"] = "private"
    bench["revision"] = "private"
    source.write_text(json.dumps(bench))
    assert summarize(source) == original
    bench["type"] = "simulated"
    source.write_text(json.dumps(bench))
    with pytest.raises(ValueError, match="measured"):
        summarize(source)

    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text('{"rank":0,"step":1}\n')
    with pytest.raises(ValueError, match="no validation"):
        summarize(metrics)
    text = json.loads((REPORTS / "text.json").read_bytes())
    row = text["samples"][0]
    with metrics.open("a") as stream:
        stream.write(json.dumps(dict(row, private="private")) + "\n")
    env = {"hardware": dict(text["hardware"], hostname="private"), "private": "private"}
    (tmp_path / "environment-0.json").write_text(json.dumps(env))
    parsed = summarize(metrics)
    assert parsed["samples"] == [row] and "private" not in json.dumps(parsed)
    with metrics.open("ab") as stream:
        stream.write(json.dumps(dict(row, step=30)).encode() + b"\n")
        stream.write(b'{"rank":0,"step":31,\n')
        stream.write(b'{"rank":0,"step":15}\n')
        stream.write(json.dumps(dict(row, step=20, validation_loss=1.25)).encode() + b"\n")
        stream.write(json.dumps(dict(row, step=20, validation_loss=0.75)).encode() + b"\n")
    assert summarize(metrics)["samples"] == [row, dict(row, step=20, validation_loss=0.75)]


def test_elastic_agent_record():
    run = json.loads((REPORTS / "elastic.json").read_bytes())
    assert run["zero"] == 3 and run["global_batch"] == 7
    assert [g["dp"] for g in run["generations"]] == [1, 1, 2, 1]
    assert all(g["dp"] == g["verified_shards"] for g in run["generations"])
    rows = run["attempts"]
    assert [r["step"] for r in rows] == [1, 2, 3, 4, 4]
    assert [r["cursor"] for r in rows] == [7, 14, 19, 26, 26]
    assert rows[-1]["first_sample"] == rows[-2]["first_sample"]
    assert rows[-1]["restart_count"] == 1
    assert run["outcome"] == {"state": "completed", "step": 4, "updates": 4, "tokens": 156}


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_reference_reports_cover_all_ops(direction):
    report = json.loads((REPORTS / f"cpu-{direction}.json").read_bytes())
    assert report["type"] == "measured" and report["device"] == "cpu"
    assert report["backward"] == (direction == "backward")
    assert {r["operation"] for r in report["samples"]} == set(OPS)
    for row in report["samples"]:
        assert row["backend"] == "torch"
        assert 0 < row["min_ms"] <= row["median_ms"] <= row["p95_ms"]


def test_scaling_report_derives_from_local_windows():
    compare = runpy.run_path(str(ROOT / "scripts/compare_runs.py"))["compare"]
    reports = [json.loads((REPORTS / f"dp-{n}.json").read_bytes()) for n in (1, 2)]
    assert compare(reports) == json.loads((REPORTS / "scaling.json").read_bytes())
    doc = (ROOT / "docs/validation.md").read_text(encoding="utf-8")
    for report in reports:
        row = (
            f"| {report['world_size']} | {report['tokens_per_second']:.1f} | "
            f"{report['median_step_ms']:.1f} | {report['p95_step_ms']:.1f} |"
        )
        assert row in doc


@pytest.mark.parametrize(
    ("backend", "count"), [("triton", 25), ("native", 10), ("cublaslt", 1), ("cutlass", 1)]
)
def test_recorded_device_pairs(backend, count):
    directions = ["forward", "backward"] if count > 1 else ["forward"]
    for direction in directions:
        report = json.loads((REPORTS / f"{backend}-{direction}.json").read_bytes())
        assert report["type"] == "measured" and report["device"].startswith("cuda")
        assert report["hardware"]["gpus"][0]["capability"] == [7, 5]
        assert report["backward"] == (direction == "backward")
        assert (report["warmup"], report["repeats"]) == (5, 20)
        rows = report["samples"]
        assert len(rows) == count * 2
        if backend == "triton":
            assert {r["operation"] for r in rows} == set(OPS)
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert (a["backend"], b["backend"]) == ("torch", backend)
            assert a["operation"] == b["operation"] and a["shapes"] == b["shapes"]
            for row in (a, b):
                assert 0 < row["min_ms"] <= row["median_ms"] <= row["p95_ms"]
                assert 0 <= row["max_abs_error"] < 2e-4


def test_training_graph_comparison():
    from statistics import median

    data = json.loads((REPORTS / "graph-training.json").read_bytes())
    parity = data["checkpoint_parity"]
    assert parity["matched"] and parity["updates"] == parity["step"] == 6
    assert parity["tokens"] == 1536 and parity["parameters"] == preset("1m").parameters()
    assert parity["weights"]["tensors"] == 39 and parity["moments"]["tensors"] == 76
    assert parity["weights"]["max_abs_error"] == parity["moments"]["max_abs_error"] == 0
    validation = data["validation"]
    a, b = (validation[mode]["samples"] for mode in ("eager", "graph"))
    assert [r["step"] for r in a] == [r["step"] for r in b] == [3, 6]
    assert [r["validation_loss"] for r in a] == [r["validation_loss"] for r in b]
    reports = data["trials"]
    compare = runpy.run_path(str(ROOT / "scripts/compare_runs.py"))["compare"]
    samples = compare(reports)["samples"]
    assert all(s["max_loss_difference"] == 0 for s in samples)
    assert len(reports) == 6
    doc = (ROOT / "docs/validation.md").read_text(encoding="utf-8")
    for mode, name, count in (("eager", "Eager", 0), ("cuda_graph", "CUDA Graph", 10)):
        group = [r for r in reports if r["execution"] == mode]
        assert len(group) == 3
        for report in group:
            assert (report["warmup"], report["repeats"], report["valid_tokens"]) == (4, 10, 2560)
            assert (report["graph_replays"], report["eager_microbatches"]) == (count, 10 - count)
            assert report["precision"] == "fp16" and report["world_size"] == 1
        speeds = [r["tokens_per_second"] for r in group]
        allocated = max(r["ranks"][0]["peak_allocated"] for r in group)
        reserved = max(r["ranks"][0]["peak_reserved"] for r in group)
        err = (group[0]["ranks"][0]["estimated_peak"] - allocated) / allocated
        row = (
            f"| {name} | {min(speeds):.1f} | {median(speeds):.1f} | {max(speeds):.1f} | "
            f"{allocated / 2**20:.2f} | {reserved / 2**20:.2f} | {err:+.1%} |"
        )
        assert row in doc


def test_native_training_and_measurements():
    from titantrain.config import Config
    from titantrain.kernels.native import SUPPORTED

    doc = (ROOT / "docs/validation.md").read_text(encoding="utf-8")
    cfg = Config.load(ROOT / "configs/native.toml")
    assert cfg.train.kernel == "native" and cfg.model.parameters() == 9_988_800
    rows = json.loads((REPORTS / "native-training.json").read_bytes())["samples"]
    assert [r["updates"] for r in rows] == [2, 4]
    assert rows[-1]["tokens"] == cfg.batch_size * cfg.model.context * cfg.train.steps
    assert all(not r["skipped"] for r in rows)
    assert f"{rows[-1]['peak_allocated'] / 2**20:.3f} MiB" in doc
    timing = {}
    for direction in ("forward", "backward"):
        samples = json.loads((REPORTS / f"native-{direction}.json").read_bytes())["samples"]
        assert {r["operation"] for r in samples} == SUPPORTED
        for r in samples:
            timing.setdefault(r["operation"], []).append(f"{r['median_ms']:.4f}")
    for op in ("rms_norm", "swiglu"):
        assert "| " + " | ".join(timing[op]) + " |" in doc


def test_allocation_recovery_record():
    run = json.loads((REPORTS / "gpu-oom.json").read_bytes())
    rows = run["steps"]
    hints = run["allocation_failures"]
    assert [e["next_micro_batch"] for e in hints] == [8, 4]
    assert run["effective_micro_batch"] == hints[-1]["next_micro_batch"]
    assert all(row["restart_count"] == len(hints) and not row["skipped"] for row in rows)
    for i, row in enumerate(rows, 1):
        assert row["step"] == row["updates"] == i
        assert row["cursor"] == i * run["global_batch"]
        assert row["valid_tokens"] == run["global_batch"] * run["context"]
        assert (
            0 < row["peak_allocated"] <= row["peak_reserved"] <= run["allocator_limit_mib"] * 2**20
        )
    assert run["outcome"] == {"state": "completed", "updates": 2, "tokens": 4096}
    assert run["verified_generations"] == len(rows) == run["outcome"]["updates"]
    assert sum(row["valid_tokens"] for row in rows) == run["outcome"]["tokens"]


def test_device_validation_tables():
    doc = (ROOT / "docs/validation.md").read_text(encoding="utf-8")
    for mb in (1, 2, 4):
        run = json.loads((REPORTS / f"gpu-mb-{mb}.json").read_bytes())
        assert run["valid_tokens"] == run["repeats"] * mb * 128
        assert run["overflows"] == run["warmup_overflows"] == 0
        (rank,) = run["ranks"]
        peak, plan = rank["peak_allocated"], rank["estimated_peak"]
        assert rank["blas_workspace"] == 2 * 8320 * 1024
        error = (plan - peak) / peak
        assert rank["memory_error_fraction"] == error
        assert f"| {peak / 2**20:.3f} | {plan / 2**20:.3f} | {error:+.3%} |" in doc
    original = json.loads((REPORTS / "gpu-training.json").read_bytes())
    assert f"{original['tokens_per_second']:,.1f} tokens/s" in doc
    events = json.loads((REPORTS / "gpu.json").read_bytes())["samples"]
    assert events[-1]["updates"] == events[-1]["step"] == 20
    assert events[-1]["tokens"] == 5120
    profile = json.loads((REPORTS / "gpu-profile.json").read_bytes())
    (device,) = profile["devices"]
    assert device["activity"]["events"] == sum(
        device[k]["events"] for k in ("compute", "nccl", "copy", "memset")
    )
    assert device["nccl_overlap_fraction"] is None
    assert f"{device['compute']['events']:,} non-NCCL kernels" in doc


def test_native_trace_summaries():
    def rows(kind):
        with (REPORTS / f"nsys-{kind}.csv").open(encoding="utf-8", newline="") as source:
            return list(csv.DictReader(source))

    kernels = rows("kern_sum")
    assert len(kernels) == 14 and all("titan::" in r["Name"] for r in kernels)
    assert sum(int(r["Instances"]) for r in kernels) == 37
    assert sum(int(r["Total Time (ns)"]) for r in kernels) == 106304
    for function in ("rms_grad_rows", "rms_grad_columns", "swiglu_grad_kernel"):
        assert any(function in r["Name"] for r in kernels)
    for kind in ("mem_time_sum", "mem_size_sum"):
        assert {row["Operation"]: int(row["Count"]) for row in rows(kind)} == {
            "[CUDA memcpy Host-to-Device]": 34,
            "[CUDA memcpy Device-to-Host]": 34,
            "[CUDA memset]": 12,
        }


def test_preset_table():
    doc = (ROOT / "docs/experiments.md").read_text(encoding="utf-8")
    present = set()
    for row in doc.splitlines():
        columns = [x.strip() for x in row.split("|")[1:-1]]
        if columns and columns[0] in PRESETS:
            name, count, vocab, ctx, dim, layers, heads, hidden = columns
            model = preset(name)
            assert name not in present
            present.add(name)
            assert count == f"{model.parameters():,}"
            assert heads == f"{model.heads} / {model.kv_heads}"
            assert [int(x.replace(",", "")) for x in (vocab, ctx, dim, layers, hidden)] == [
                model.vocab_size,
                model.context,
                model.dim,
                model.layers,
                model.hidden,
            ]
    assert present == set(PRESETS)


def test_relative_documentation_links():
    for doc in [
        *ROOT.glob("*.md"),
        *(ROOT / "docs").glob("*.md"),
        *(ROOT / "examples").rglob("*.md"),
    ]:
        content = doc.read_text(encoding="utf-8")
        for ref in re.findall(r"\]\(([^)]+)\)", content):
            if "://" in ref or ref.startswith("mailto:"):
                continue
            path, _, anchor = ref.partition("#")
            target = (doc.parent / path if path else doc).resolve()
            assert target.is_relative_to(ROOT) and target.exists(), (doc, ref)
            if anchor and target.suffix == ".md":
                headings = re.findall(
                    r"^#+ (.+)$", target.read_text(encoding="utf-8"), flags=re.MULTILINE
                )
                assert anchor in {
                    re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings
                }, (doc, ref)
