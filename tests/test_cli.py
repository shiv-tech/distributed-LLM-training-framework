import json
from pathlib import Path

import pytest
import torch

from titantrain.benchmark import case
from titantrain.cli import main
from titantrain.config import Config
from titantrain.kernels.api import run
from titantrain.kernels.reference import OPS


def test_examples():
    for path in Path("configs").glob("*.toml"):
        assert Config.load(path).model.parameters() > 0


def test_cli_inspect(capsys):
    main(["plan", "-c", "configs/hybrid.toml", "--vram-gib", "4", "--local-gpus", "4"])
    out = json.loads(capsys.readouterr().out)
    assert len(out["ranks"]) == 8 and out["recommendations"]
    main(["simulate", "--pp", "2", "--microbatches", "3"])
    assert "Simulated" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["train", "--set", "model.tpy_o=42"])


@pytest.mark.parametrize("op", OPS)
def test_reference_gradients(op):
    inputs, options = case(op, torch.device("cpu"), torch.float32, 13, 22)
    variables = [x.requires_grad_() for x in inputs if x.is_floating_point()]
    output = run(op, *inputs, **options)
    grads = torch.autograd.grad(output, variables, torch.ones_like(output))
    assert all(g.isfinite().all() for g in grads)


def test_cpu_benchmark(tmp_path):
    path = tmp_path / "report.json"
    main(
        [
            "bench",
            "kernels",
            "--ops",
            "gelu,rms_norm,gqa",
            "--set",
            "train.device=cpu",
            "--out",
            str(path),
            "--repeats",
            "2",
            "--backward",
        ]
    )
    result = json.loads(path.read_text())
    assert result["type"] == "measured" and len(result["samples"]) == 3
    assert all(r["median_ms"] > 0 for r in result["samples"])


def test_graph_benchmark_rejects_cpu_and_other_suites(capsys):
    with pytest.raises(SystemExit):
        main(["bench", "kernels", "--set", "train.device=cpu", "--graph"])
    assert "forward GPU" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["bench", "training", "--graph"])
    assert "only available for kernel benchmarks" in capsys.readouterr().err


@pytest.mark.parametrize("library", ["cutlass", "cublaslt"])
def test_library_benchmarks_cannot_fallback(library, capsys):
    args = ["bench", "kernels", "--backend", library, "--set", "train.device=cpu"]
    with pytest.raises(SystemExit):
        main(args)
    assert "require a CUDA device" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*args, "--backward"])
    assert "forward-only" in capsys.readouterr().err


def test_cli_end_to_end(tmp_path, capsys):
    txt = tmp_path / "train.txt"
    txt.write_text("hello there\n" * 12)
    binfile = tmp_path / "train.bin"
    bpe = tmp_path / "vocab.json"
    main(["bpe", str(txt), str(bpe)])
    main(["tokenize", str(txt), str(binfile), "--tokenizer", "bpe:" + str(bpe)])
    main(
        [
            "train",
            "--set",
            "train.steps=1",
            "--set",
            "model.context=8",
            "--set",
            "train.device=cpu",
            "--set",
            f"data.path={binfile}",
            "--set",
            f"run.output={tmp_path}",
            "--set",
            "run.checkpoint_every=1",
        ]
    )
    weights = tmp_path / "weights.pt"
    main(["export", str(tmp_path / "checkpoints"), str(weights)])
    main(["generate", str(weights), "hello", "--tokenizer", "bpe:" + str(bpe), "--tokens", "1"])
    assert "hello" in capsys.readouterr().out
