"""Pure rank placement functions for preflight and the control plane."""

from dataclasses import dataclass
from itertools import product

from ..config import ParallelConfig


@dataclass(frozen=True, order=True)
class Coordinate:
    d: int
    t: int
    p: int


def coordinates(config: ParallelConfig) -> list[Coordinate]:
    ranges = {"d": range(config.dp), "t": range(config.tp), "p": range(config.pp)}
    return [
        Coordinate(**dict(zip(config.placement, row, strict=True)))
        for row in product(*(ranges[k] for k in config.placement))
    ]


def lines(config: ParallelConfig, axis: str) -> list[tuple[int, ...]]:
    if axis not in {"d", "p", "t"}:
        raise ValueError("axis must be d, p or t")
    result: dict[tuple[int, ...], list[int]] = {}
    for rank, coord in enumerate(coordinates(config)):
        key = tuple(getattr(coord, k) for k in "dpt" if k != axis)
        result.setdefault(key, []).append(rank)
    return [tuple(line) for line in result.values()]
