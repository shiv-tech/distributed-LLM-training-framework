"""Repartition non-divisible weights and optimizer moments with one source in memory."""

import weakref

import pytest
import torch

from titantrain.config import ParallelConfig
from titantrain.optim.reshard import reshard
from titantrain.parallel.comm import Group
from titantrain.parallel.topology import Mesh


def _slice(x, world, rank, stage, *, padding):
    if not stage:
        return x.clone()
    width = (x.numel() + world - 1) // world
    piece = x.flatten()[rank * width : (rank + 1) * width].clone()
    if stage == 3:
        return torch.nn.functional.pad(piece, (0, width - piece.numel()), value=padding)
    return piece


def _owner(stage, n, degree, rank):
    full = torch.arange(n, dtype=torch.float32).view(1, -1)
    # Poison source padding to prove it never migrates into the new partition.
    weight = _slice(full, degree, rank, 3 if stage == 3 else 0, padding=-99)
    moments = {
        k: _slice(full.flatten() + offset, degree, rank, stage, padding=-99)
        for k, offset in (("m", 1), ("v", 2))
    }
    return {
        "model": {"w": weight, "tied": weight.detach(), "packed": torch.tensor([12])},
        "optimizer": {"states": {"w": moments}, "steps": 8},
        "shapes": {"w": (1, n), "tied": (1, n)},
        "progress": {"cursor": 18},
    }


@pytest.mark.parametrize("stage", range(4))
@pytest.mark.parametrize(("old_dp", "new_dp"), [(1, 4), (3, 7), (7, 3), (8, 1)])
def test_uneven_slices_and_ties(stage, old_dp, new_dp):
    old = ParallelConfig(dp=old_dp, zero=stage)
    for n in (1, 3, 8, 13, 31):
        full = torch.arange(n, dtype=torch.float32)
        for rank in range(new_dp):
            mesh = Mesh(dp=Group(tuple(range(new_dp)), rank))
            owners = (_owner(stage, n, old_dp, i) for i in range(old_dp))
            state = reshard(owners, mesh, old)
            assert state["progress"] == {"cursor": 18}
            assert state["optimizer"]["steps"] == 8
            model = state["model"]
            assert model["packed"].item() == 12
            assert model["w"].data_ptr() == model["tied"].data_ptr()
            expected = (
                _slice(full, new_dp, rank, stage, padding=0) if stage == 3 else full.view(1, -1)
            )
            torch.testing.assert_close(model["w"], expected)
            for key, offset in (("m", 1), ("v", 2)):
                actual = state["optimizer"]["states"]["w"][key]
                torch.testing.assert_close(
                    actual, _slice(full + offset, new_dp, rank, stage, padding=0)
                )


def test_source_lifetime():
    def owners():
        previous = []
        for i in range(9):
            assert all(ref() is None for ref in previous)
            part = _owner(3, 77, 9, i)
            previous = [
                weakref.ref(part["model"]["w"]),
                weakref.ref(part["model"]["tied"]),
                weakref.ref(part["optimizer"]["states"]["w"]["m"]),
            ]
            yield part
            del part

    result = reshard(owners(), Mesh(), ParallelConfig(dp=9, zero=3))
    torch.testing.assert_close(result["model"]["w"], torch.arange(77.0))


def test_reject_bad_owner():
    old = ParallelConfig(dp=2, zero=3)
    first, last = (_owner(3, 5, 2, i) for i in range(2))
    with pytest.raises(ValueError, match="missing checkpoint owner"):
        reshard([first], Mesh(), old)
    with pytest.raises(ValueError, match="extra checkpoint owner"):
        reshard([first, last, last], Mesh(), old)
    last["model"]["tied"] = last["model"]["tied"].clone()
    with pytest.raises(ValueError, match="aliases"):
        reshard([first, last], Mesh(), old)
    last["model"]["w"] = last["model"]["w"][:1]
    with pytest.raises(ValueError, match="shard length"):
        reshard([first, last], Mesh(), old)
