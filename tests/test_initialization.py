"""Stage-3 initialization must allocate owned values without a dense model per worker."""

import json
import os
import runpy
import sys
import weakref
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from distributed_utils import launch

from titantrain.config import Config, ModelConfig, ParallelConfig, TrainConfig
from titantrain.initialization import initialize_stages
from titantrain.model import DecoderStage, Transformer
from titantrain.optim.shard import local_part
from titantrain.parallel.comm import Group
from titantrain.parallel.pipeline import make_stages
from titantrain.parallel.topology import Mesh


def _mesh(config, dp, tp, pp):
    return Mesh(
        config,
        dp=Group(tuple(range(config.dp)), dp),
        tp=Group(tuple(range(config.tp)), tp),
        pp=Group(tuple(range(config.pp)), pp),
    )


@pytest.mark.parametrize("position", ["learned", "rope", "none"])
@pytest.mark.parametrize("tied", [False, True])
def test_owned_values_match_eager_stage(position, tied):
    cfg = Config(
        model=ModelConfig(
            66, 6, 16, 5, 4, 1, 34, position=position, tie_embeddings=tied, bias=True, norm="layer"
        ),
        train=TrainConfig(seed=175),
        parallel=ParallelConfig(dp=3, tp=2, pp=2, zero=3),
    )
    for tp in range(2):
        for pp in range(2):
            mesh = _mesh(cfg.parallel, 0, tp, pp)
            eager = make_stages(cfg, mesh)
            dense = dict(eager.named_parameters())
            for dp in range(3):
                mesh = _mesh(cfg.parallel, dp, tp, pp)
                owned = initialize_stages(cfg, mesh)
                actual = dict(owned.named_parameters())
                assert actual.keys() == dense.keys()
                for name, value in actual.items():
                    expected = local_part(dense[name], mesh.dp, pad=True)
                    torch.testing.assert_close(value, expected, rtol=0, atol=0)
                    assert value.untyped_storage().nbytes() == value.numel() * value.element_size()
                assert not any(buf.is_meta for buf in owned.buffers())
                if position == "rope":
                    assert len(list(owned.buffers())) == 2


def test_seeded_storage_released_per_parameter(monkeypatch):
    cfg = Config(
        model=ModelConfig(37, 8, 16, 4, 4, 2, 33, bias=True),
        parallel=ParallelConfig(dp=3, zero=3),
    )
    mesh = _mesh(cfg.parallel, 2, 0, 0)
    previous = []
    original = DecoderStage.initial_value

    def observed(self, name, param, seed):
        assert param.is_meta
        assert all(ref() is None for ref in previous), "retained prior dense parameter"
        result = original(self, name, param, seed)
        previous.append(weakref.ref(result))
        return result

    monkeypatch.setattr(DecoderStage, "initial_value", observed)
    model = initialize_stages(cfg, mesh)
    assert len(previous) == len(list(model.parameters()))
    assert model["0"].embedding.tokens.weight is model["0"].output.head.weight
    assert all(ref() is None for ref in previous)


@pytest.mark.parametrize("mode", ["full", "lora", "qlora"])
def test_portable_and_owned_restart_skip_initialization(tmp_path, mode, monkeypatch):
    path = tmp_path / "portable.pt"
    cfg = Config(
        model=ModelConfig(65, 7, 12, 2, 3, 1, 31, bias=True),
        train=TrainConfig(mode=mode, weights=str(path), lora_rank=3),
        parallel=ParallelConfig(dp=3, zero=3),
    )
    Transformer(cfg.model, seed=17).save(path)
    single = replace(cfg, parallel=ParallelConfig())
    eager = initialize_stages(single, Mesh())
    dense = dict(eager.named_parameters())
    mesh = _mesh(cfg.parallel, 2, 0, 0)

    def unexpected(*args, **kwargs):
        pytest.fail("generated dense weights despite a complete source")

    monkeypatch.setattr(DecoderStage, "initial_value", unexpected)
    owned = initialize_stages(cfg, mesh)
    for name, value in owned.named_parameters():
        expected = local_part(dense[name], mesh.dp, pad=True)
        torch.testing.assert_close(value, expected, atol=0, rtol=0)
    path.unlink()
    monkeypatch.setattr("titantrain.initialization.pack", unexpected)
    retry = initialize_stages(cfg, mesh, restored=owned.state_dict())
    torch.testing.assert_close(retry.state_dict(), owned.state_dict(), rtol=0, atol=0)


def test_bad_tied_import(tmp_path):
    path = tmp_path / "bad.pt"
    cfg = Config(
        ModelConfig(33, 7, 12, 2, 3, 1, 31),
        ParallelConfig(zero=3),
        train=TrainConfig(mode="continue", weights=str(path)),
    )
    weights = Transformer(cfg.model).state_dict()
    weights["output.head.weight"] = weights["output.head.weight"] + 1
    torch.save({"config": cfg.to_dict()["model"], "weights": weights}, path)
    with pytest.raises(ValueError, match="tied embedding"):
        initialize_stages(cfg, Mesh(cfg.parallel))


def _mismatch(mesh):
    path = Path(os.environ["TT_INITIAL_WEIGHTS"]) / f"rank-{mesh.rank}.pt"
    cfg = Config(
        ModelConfig(33, 7, 12, 2, 3, 1, 31),
        mesh.config,
        train=TrainConfig(mode="full", weights=str(path)),
    )
    Transformer(cfg.model, seed=mesh.rank).save(path)
    with pytest.raises(ValueError, match="portable weights"):
        initialize_stages(cfg, mesh)


@pytest.mark.distributed
def test_detect_divergent_base_files(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_INITIAL_WEIGHTS", str(tmp_path))
    launch(tmp_path, ParallelConfig(dp=2, zero=3), _mismatch)


def test_reject_incompatible_restart_before_materialization(tmp_path, monkeypatch):
    from titantrain.config import RunConfig
    from titantrain.trainer import train

    cfg = Config(
        model=ModelConfig(33, 7, 12, 2, 3, 1, 31),
        parallel=ParallelConfig(zero=3),
        train=TrainConfig(device="cpu", steps=1),
        run=RunConfig(str(tmp_path), checkpoint_every=1),
    )
    train(cfg)
    restart = replace(cfg, model=replace(cfg.model, bias=True), run=replace(cfg.run, resume=True))
    monkeypatch.setattr("titantrain.trainer.initialize_stages", lambda *_a, **_kw: pytest.fail())
    with pytest.raises(ValueError, match="incompatible restart"):
        train(restart)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process memory accounting")
def test_local_rss_benchmark():
    tools = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/profile_init.py"))
    cfg = Config(
        model=ModelConfig(33, 7, 12, 2, 3, 1, 31),
        parallel=ParallelConfig(dp=3, zero=3),
    )
    rows = [tools["sample"](cfg, 1, name) for name in ("eager", "deferred")]
    assert all(r["peak_rss_bytes"] >= r["peak_before_bytes"] > 0 for r in rows)
    assert rows[0]["owned_sha256"] == rows[1]["owned_sha256"]
    assert tools["compare"](rows)["deferred_median_peak_rss_bytes"] == rows[1]["peak_rss_bytes"]
    with pytest.raises(ValueError, match="disagree"):
        tools["compare"]([rows[0], dict(rows[1], owned_sha256="different")])
    with pytest.raises(ValueError, match="paired"):
        tools["compare"](rows[:1])


def test_published_memory_samples():
    root = Path(__file__).resolve().parents[1]
    record = json.loads((root / "docs/results/initialization.json").read_bytes())
    rows = record["samples"]
    assert len(rows) == 2 * record["repeats"]
    matches = runpy.run_path(str(root / "scripts/profile_init.py"))["compare"](rows)
    assert all(record[k] == v for k, v in matches.items())
    doc = (root / "docs/validation.md").read_text(encoding="utf-8")
    for peak in matches.values():
        assert f"{peak / 2**20:.3f}" in doc
