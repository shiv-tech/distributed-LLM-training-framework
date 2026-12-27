import json
import math
import os
from dataclasses import replace

import pytest
import torch
from distributed_utils import launch

from titantrain.checkpoint import Checkpoints
from titantrain.config import (
    Config,
    DataConfig,
    ModelConfig,
    ParallelConfig,
    RunConfig,
    TrainConfig,
)
from titantrain.data.loader import BatchSource
from titantrain.export import export
from titantrain.model import Transformer
from titantrain.optim.shard import local_part
from titantrain.parallel.tensor import shard_axis, split
from titantrain.parallel.topology import Mesh
from titantrain.trainer import Trainer, learning_rate, train


def tiny(**options):
    return Config(
        model=ModelConfig(64, 8, 16, 4, 4, 1, 32),
        data=DataConfig(synthetic_samples=23),
        train=TrainConfig(steps=4, global_batch=7, micro_batch=2, decay="constant", **options),
    )


def test_scheduler():
    t = TrainConfig(steps=6, warmup=2, lr=1.0, min_lr=0.1, decay="linear")
    assert [learning_rate(t, i) for i in range(6)] == pytest.approx([0.5, 1, 1, 0.7, 0.4, 0.1])
    assert learning_rate(replace(t, decay="cosine"), 5) == pytest.approx(0.1)


def test_completed_async_generation_publishes_at_next_boundary(tmp_path, monkeypatch):
    cfg = replace(
        tiny(device="cpu"),
        run=RunConfig(output=str(tmp_path), checkpoint_every=2, asynchronous=True),
    )
    original = Checkpoints.save

    def finish_io(self, *args, **kwargs):
        tag = original(self, *args, **kwargs)
        # Deterministically finish the background I/O before the next step.
        self.pending[1].result(timeout=30)
        assert not self.writing
        return tag

    monkeypatch.setattr(Checkpoints, "save", finish_io)

    def committed_before_next_save(row):
        if row["step"] == 4:
            assert len(list((tmp_path / "checkpoints").glob("*/manifest.json"))) == 1

    train(cfg, (committed_before_next_save,))
    assert len(list((tmp_path / "checkpoints").glob("*/manifest.json"))) == 2


@pytest.mark.parametrize("stage", [0, 3])
def test_resume_reproduces_updates_and_callbacks(tmp_path, stage):
    cfg = tiny(evaluate_every=2, deterministic=True, device="cpu")
    cfg = replace(
        cfg,
        model=replace(cfg.model, dropout=0.2),
        parallel=ParallelConfig(zero=stage),
        run=RunConfig(str(tmp_path / "full"), checkpoint_every=2),
    )
    rows = []
    progress = train(cfg, callbacks=(rows.append,))
    assert progress.step == 4 and progress.cursor == 23 and progress.tokens == 184
    assert len(rows) == 4 and math.exp(rows[-1]["validation_loss"]) == rows[-1]["perplexity"]
    part = replace(
        cfg, train=replace(cfg.train, steps=2), run=replace(cfg.run, output=str(tmp_path / "part"))
    )
    train(part)
    resumed = []
    train(replace(cfg, run=replace(part.run, resume=True)), callbacks=(resumed.append,))
    assert [r["loss"] for r in resumed] == [r["loss"] for r in rows[2:]]
    for key in ("model", "optimizer", "progress", "scheduler"):
        states = []
        for root in ["full", "part"]:
            with Checkpoints(tmp_path / root / "checkpoints", Mesh(cfg.parallel)) as store:
                states.append(store.restore()[key])
        if key == "optimizer":
            assert states[0]["kind"] == states[1]["kind"] == "adamw"
            assert states[0]["steps"] == states[1]["steps"] == 4
            torch.testing.assert_close(states[0]["states"], states[1]["states"], rtol=0, atol=0)
        elif key == "model":
            torch.testing.assert_close(*states, rtol=0, atol=0)
        else:
            assert states[0] == states[1]
    status = json.loads((tmp_path / "part" / "status.json").read_text())
    assert status["state"] == "completed" and status["updates"] == 4
    export(tmp_path / "part" / "checkpoints", tmp_path / "weights.pt")
    model = Transformer.load(tmp_path / "weights.pt")
    assert model(torch.arange(8)[None, :]).isfinite().all()


@pytest.mark.parametrize("mode", ["continue", "full", "lora"])
def test_initialization_modes(tmp_path, mode):
    cfg = tiny()
    path = tmp_path / "initial.pt"
    Transformer(cfg.model).save(path)
    cfg = replace(cfg, train=replace(cfg.train, weights=str(path), mode=mode))
    runner = Trainer(cfg, Mesh())
    before = {k: p.detach().clone() for k, p in runner.stages.named_parameters()}
    record = runner.step(BatchSource(cfg, Mesh()).next())
    assert not record["skipped"]
    changed = [n for n, p in runner.stages.named_parameters() if not torch.equal(p, before[n])]
    assert changed
    if mode == "lora":
        # Decoupled weight decay also updates A on step one when dA is still zero.
        assert all(k.endswith((".a", ".b")) for k in changed)
        assert any(k.endswith(".b") for k in changed)
        with Checkpoints(tmp_path / "checkpoints", Mesh()) as store:
            store.save(1, runner.state())
        export(tmp_path / "checkpoints", tmp_path / "merged.pt")
        merged = Transformer.load(tmp_path / "merged.pt")
        x = torch.arange(8)[None, :]
        torch.testing.assert_close(merged(x), runner.stages["0"](x), atol=1e-6, rtol=1e-5)


def test_resume_finetune_requires_same_input_but_no_base_file(tmp_path):
    source = tmp_path / "qa.jsonl"
    source.write_text('{"prompt":"Q","response":"A"}\n')
    base = tmp_path / "source.pt"
    model = ModelConfig(258, 8, 16, 2, 4, 1, 32)
    Transformer(model).save(base)
    cfg = Config(
        model=model,
        data=DataConfig(path=str(source)),
        train=TrainConfig(steps=1, mode="sft", weights=str(base), device="cpu"),
        run=RunConfig(output=str(tmp_path / "finetune"), checkpoint_every=1),
    )
    assert train(cfg).tokens == 2
    base.unlink()
    retry = replace(cfg, run=replace(cfg.run, resume=True), train=replace(cfg.train, steps=2))
    assert train(retry).tokens == 4
    source.write_text('{"prompt":"Q","response":"B"}\n')
    with pytest.raises(ValueError, match="content changed"):
        train(retry)
    with pytest.raises(ValueError, match="prompt and response"):
        replace(cfg, data=DataConfig(path="bad.bin"))


def _hybrid(mesh):
    cfg = tiny(device=mesh.device.type)
    reference_mesh = Mesh(device=mesh.device)
    for zero in (0, 1, 2, 3):
        mesh.config = replace(mesh.config, zero=zero, bucket_mb=0.002)
        parallel = replace(cfg, parallel=mesh.config)
        actual = Trainer(parallel, mesh)
        expected = Trainer(cfg, reference_mesh)
        local = BatchSource(parallel, mesh)
        global_source = BatchSource(cfg, reference_mesh)
        for _ in range(2):
            ref = expected.step(global_source.next())
            row = actual.step(local.next())
            if zero == 2:
                assert row["grad_buckets"] > 1
                if mesh.dp.size > 1 and mesh.config.chunks == 1:
                    assert row["grad_buckets_in_backward"] == row["grad_buckets"]
                elif mesh.dp.size == 1:
                    assert row["grad_buckets_in_backward"] == 0
            assert 0 <= row["pp_wait_seconds"] <= row["pp_elapsed_seconds"]
            if mesh.device.type == "cuda" and mesh.pp.size > 1:
                assert 0 <= row["pp_stream_wait_fraction"] <= 1.001
                assert row["pp_stream_seconds"] > 0
            else:
                assert "pp_stream_seconds" not in row
            assert row["loss"] == pytest.approx(ref["loss"], abs=3e-6)
            assert row["grad_norm"] == pytest.approx(ref["grad_norm"], abs=1e-5)
            for stage in actual.stages.values():
                for name, p in stage.named_parameters():
                    full = expected.stages["0"].get_parameter(name)
                    if shard_axis(p) is not None:
                        full = split(full, mesh.tp, shard_axis(p))
                    if zero == 3:
                        full = local_part(full, mesh.dp, pad=True)
                    torch.testing.assert_close(
                        p,
                        full,
                        atol=2e-5,
                        rtol=2e-4,
                        msg=f"{mesh.coord} stage {zero}, {name}, max error {(p - full).abs().max()}",
                    )
        actual.close()
        expected.close()


@pytest.mark.distributed
@pytest.mark.parametrize(("dp", "tp", "pp"), [(2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 2)])
def test_hybrid(tmp_path, dp, tp, pp):
    if dp * tp * pp >= 8 and not os.getenv("TITANTRAIN_TEST_8"):
        pytest.skip("set TITANTRAIN_TEST_8=1 to run eight concurrent workers")
    launch(tmp_path, ParallelConfig(dp=dp, tp=tp, pp=pp, sequence=tp > 1, timeout_s=90), _hybrid)


@pytest.mark.distributed
def test_interleaved_dp_shards(tmp_path):
    if not os.getenv("TITANTRAIN_TEST_8"):
        pytest.skip("set TITANTRAIN_TEST_8=1 for four concurrent workers")
    launch(
        tmp_path,
        ParallelConfig(dp=2, pp=2, chunks=2, schedule="interleaved", timeout_s=90),
        _hybrid,
    )


@pytest.mark.cuda
@pytest.mark.parametrize(("dp", "tp", "pp"), [(2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 2)])
def test_nccl_updates(tmp_path, dp, tp, pp):
    """Compare every local FP32 weight shard to an unpartitioned model on the same GPU."""
    if not torch.distributed.is_nccl_available() or torch.cuda.device_count() < dp * tp * pp:
        pytest.skip(f"requires NCCL and {dp * tp * pp} visible GPUs")
    launch(
        tmp_path,
        ParallelConfig(dp=dp, tp=tp, pp=pp, sequence=tp > 1, timeout_s=180),
        _hybrid,
        device="cuda",
    )
