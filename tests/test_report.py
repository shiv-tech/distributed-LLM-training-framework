"""Safety and consistency of explicitly exported, standalone HTML reports."""

import base64
import hashlib
import json
import re
from pathlib import Path

import pytest

from titantrain.cli import main
from titantrain.config import Config, ParallelConfig, RunConfig
from titantrain.monitor.files import atomic_json

pytest.importorskip("pydantic", minversion="2.7")
from titantrain.monitor.report import write_report


@pytest.fixture
def assets(tmp_path):
    ui = tmp_path / "dist"
    bundle = ui / "report"
    bundle.mkdir(parents=True)
    (ui / "mark.svg").write_bytes(b"<svg/>")
    for name, body in {
        "report.js": "const view = 1;\r\n",
        "report.css": "body{}",
        "NOTICE.txt": "</script><script>alert(1)</script> &",
        "THIRD_PARTY_LICENSES.md": "Font notices",
    }.items():
        (bundle / name).write_bytes(body.encode())
    return ui


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "runs"
    run = root / "selected"
    config = Config(parallel=ParallelConfig(dp=2), run=RunConfig(output="private-path"))
    atomic_json(run / "config.json", config.to_dict())
    atomic_json(run / "status.json", {"state": "completed", "error": "private-error"})
    gpu = {"name": "Test <GPU>", "index": 0, "capability": [8, 0], "vram": 2048, "id": "private-id"}
    atomic_json(
        run / "environment-0.json",
        {
            "created": 1234,
            "hardware": {"gpus": [gpu]},
            "revision": "12345abc",
            "source_sha256": "private-string",
            "worker": "private-host",
        },
    )
    atomic_json(
        run / "plan.json", {"stages": [{"estimated_peak": 512}], "memory": {"estimated_peak": 512}}
    )
    atomic_json(
        run / "checkpoints" / "step-000000000002-1234567890123456789" / "manifest.json",
        {
            "tag": "step-000000000002-1234567890123456789",
            "shards": [{"size": 25, "path": "private-file"}],
        },
    )
    atomic_json(
        run / "checkpoints" / "step-private" / "manifest.json",
        {
            "tag": "step-private",
            "shards": [{"size": 1}],
        },
    )
    profile = json.loads(Path("docs/results/gpu-profile.json").read_bytes())
    profile["devices"][0]["top_kernels"] = [{"name": "private-kernel"}]
    atomic_json(run / "rank-1.profile.json", profile)
    (run / "metrics.jsonl").write_text(
        '{"step":1}\n{"step":2,"loss":42}\n{"step":3}\n'
        '{"step":2,"restart_count":1,"loss":0.5,"lr":NaN,"text":"private-input","first_sample":67891}\n'
        '{"ste',
        encoding="utf-8",
    )
    (run / "rank-1.jsonl").write_text('{"step":2,"rank":1,"loss":0.5}\n', encoding="utf-8")
    return root


def test_cli_export_embeds_only_selected_measurements(tmp_path, root, assets, monkeypatch):
    output = tmp_path / "run.html"
    monkeypatch.setenv("TITANTRAIN_ADMIN_TOKEN", "private-secret")
    main(
        [
            "report",
            "--root",
            str(root),
            "--run",
            "selected",
            "--limit",
            "1",
            "--ui",
            str(assets),
            "--out",
            str(output),
        ]
    )
    page = output.read_bytes().decode()
    assert "private-" not in page and "67891" not in page
    assert "connect-src 'none'" in page and page.count("</script>") == 2
    script = page.split("</script><script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert "script-src 'sha256-" + digest + "'" in page
    payload = re.search(r'type="application/json">(.*?)</script>', page)
    assert payload
    report = json.loads(payload.group(1))
    assert report["licenses"].startswith("</script>")
    (record,) = report["runs"]
    details = record["details"]
    assert details["name"] == "selected" and details["managed"] is False
    assert details["revision"] == "12345abc" and "source_sha256" not in details
    assert details["stage_estimates"] == [512] and details["gpus"][0]["name"] == "Test <GPU>"
    assert details["checkpoints"] == [
        {"tag": "step-000000000002-1234567890123456789", "shards": 1, "bytes": 25}
    ]
    first, second = record["workers"]
    assert (
        first["rows"]
        == [details["last"]]
        == [{"step": 2, "rank": 0, "loss": 0.5, "restart_count": 1, "skipped": False}]
    )
    assert first["trace"] is None and second["trace"]["devices"][0]["compute"]["events"] > 0
    assert second["rows"][0]["rank"] == 1
    assert not (root / ".jobs.sqlite3").exists()


@pytest.mark.parametrize(
    "names,limit",
    [
        ([], 1),
        (["../x"], 1),
        (["selected", "selected"], 1),
        (["selected"], 0),
        (["selected"], 20001),
        (["selected", "missing"], 5),
    ],
)
def test_rejected_export_keeps_previous_file(root, assets, tmp_path, names, limit):
    output = tmp_path / "published" / "results.html"
    output.parent.mkdir()
    output.write_bytes(b"existing")
    with pytest.raises(ValueError):
        write_report(root, names, assets, output, limit=limit)
    assert output.read_bytes() == b"existing"
    assert list(output.parent.iterdir()) == [output]


def test_rejects_unsafe_bundle_and_empty_runs(root, assets, tmp_path):
    output = tmp_path / "run.html"
    path = root / "selected" / "metrics.jsonl"
    with pytest.raises(ValueError, match="html"):
        write_report(root, ["selected"], assets, path)
    path.unlink()
    with pytest.raises(ValueError, match="rank zero"):
        write_report(root, ["selected"], assets, output)
    (assets / "report" / "report.js").write_bytes(b"</SCRIPT>")
    with pytest.raises(ValueError, match="closing tag"):
        write_report(root, ["selected"], assets, output)
    assert not output.exists()
