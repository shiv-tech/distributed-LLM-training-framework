from dataclasses import replace

import pytest
import torch

from titantrain.config import PRESETS, Config, ModelConfig, ParallelConfig, preset
from titantrain.model import Transformer, layer_range
from titantrain.parallel.topology import coordinates, lines


@pytest.mark.parametrize("key", PRESETS)
def test_presets_match_meta_model(key):
    cfg = preset(key)
    with torch.device("meta"):
        model = Transformer(cfg)
    assert cfg.parameters() == sum(p.numel() for p in model.parameters())
    assert 0.9 < cfg.parameters() / (int(key[:-1]) * (1e6 if key.endswith("m") else 1e9)) < 1.1


def test_config_roundtrip_and_rejections():
    cfg = Config.load(None, ("model.preset=10m", "train.micro_batch=3", "parallel.dp=2"))
    assert cfg.batch_size == 6
    assert Config.from_dict(cfg.to_dict()) == cfg
    for override in [
        "model.typo=20",
        "dp=1",
        "parallel.dp=0",
        "parallel.tp=3",
        "model.dim=4.5",
        "parallel.placement=tdt",
        "train.deterministic=1",
        "parallel.zero=5",
        "parallel.sequence=true",
        "parallel.elastic=true",
        "train.lr=NaN",
        "train.mode=sft",
        "train.precision=int8",
        "parallel.chunks=2",
    ]:
        with pytest.raises(ValueError):
            Config.load(None, (override,))
    assert ParallelConfig(elastic=True, tp=2).for_world(6).dp == 3
    with pytest.raises(ValueError):
        ParallelConfig(elastic=True, tp=2).for_world(5)


def test_native_precision_and_device():
    base = ("train.kernel=native",)
    assert Config.load(None, (*base, "train.device=cuda")).train.kernel == "native"
    for precision in ("fp16", "bf16", "fp8"):
        with pytest.raises(ValueError, match="fp32"):
            Config.load(None, (*base, f"train.precision={precision}"))
    with pytest.raises(ValueError, match="CUDA"):
        Config.load(None, (*base, "train.device=cpu"))


def test_placement():
    for placement in ("dpt", "ptd", "dtp"):
        cfg = ParallelConfig(dp=2, tp=2, pp=3, placement=placement)
        table = coordinates(cfg)
        assert len(set(table)) == 12
        for axis in "dtp":
            grouped = lines(cfg, axis)
            assert sorted(r for g in grouped for r in g) == list(range(12))
            for g in grouped:
                assert [getattr(table[r], axis) for r in g] == list(range(getattr(cfg, axis + "p")))
    assert [list(layer_range(5, 3, i)) for i in range(3)] == [[0, 1], [2, 3], [4]]


@pytest.mark.parametrize(
    ("kv", "norm", "act", "position", "tied"),
    [
        (1, "rms", "swiglu", "rope", True),
        (2, "layer", "gelu", "learned", False),
        (4, "rms", "gelu", "none", False),
    ],
)
def test_causal_decoder(tmp_path, kv, norm, act, position, tied):
    cfg = ModelConfig(
        64,
        9,
        32,
        2,
        4,
        kv,
        64,
        norm=norm,
        activation=act,
        bias=True,
        window=4,
        position=position,
        tie_embeddings=tied,
    )
    m = Transformer(cfg)
    assert cfg.parameters() == sum(p.numel() for p in m.parameters())
    x = torch.randint(64, (3, 9))
    z = x.clone()
    z[:, 5:] = (z[:, 5:] + 1) % 64
    torch.testing.assert_close(m(x)[:, :5], m(z)[:, :5])
    y = torch.randint(64, (3, 9))
    y[:, 6:] = -100
    loss = m.loss(x, y)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    assert (m.embedding.tokens.weight is m.output.head.weight) == tied
    p = tmp_path / "lm.pt"
    m.save(p)
    actual = Transformer.load(p)
    assert torch.equal(m(x), actual(x))
    assert torch.equal(m.generate(x, 3), actual.generate(x, 3))
    assert actual.generate(x, 2, temperature=1, top_k=5).shape == (3, 11)
    assert m.training
    assert m.loss(x, torch.full_like(x, -100)).item() == 0
    with pytest.raises(ValueError):
        m(torch.cat((x, x), dim=1))


def test_selective_recompute():
    cfg = replace(ModelConfig(), dim=32, hidden=64, vocab_size=64, dropout=0.2)
    x = torch.randint(64, (2, 8))
    grads = []
    for recompute in (0, 1, 2):
        model = Transformer(cfg, recompute=recompute)
        torch.manual_seed(2)
        model.loss(x, x).backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    for grad in grads[1:]:
        torch.testing.assert_close(grads[0], grad)


def test_generation_stop_and_vocabulary():
    model = Transformer(ModelConfig(32, 4, 8, 1, 2, 1, 16))
    ids = torch.tensor([[1, 2], [3, 4]])
    actual = model.generate(ids, 10, eos_id=0, vocab_limit=1)
    assert actual.shape == (2, 3) and (actual[:, -1] == 0).all()
    assert model.training
    with pytest.raises(ValueError):
        model.generate(ids, 3, vocab_limit=33)
    with pytest.raises(ValueError):
        model.generate(ids[:, :0], 3)
