"""Device-independent pipeline execution order and discrete-time simulation."""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True, slots=True)
class Event:
    stage: int
    micro: int
    backward: bool

    def label(self) -> str:
        return f"{'B' if self.backward else 'F'}{self.micro}@{self.stage}"


@dataclass(frozen=True)
class Schedule:
    stages: int
    ticks: tuple[tuple[Event | None, ...], ...]

    @property
    def width(self) -> int:
        return len(self.ticks[0])

    def local(self, rank: int):
        for tick, row in enumerate(self.ticks):
            if (event := row[rank]) is not None:
                yield tick, event

    @property
    def bubble(self) -> float:
        slots = len(self.ticks) * self.width
        return sum(e is None for row in self.ticks for e in row) / slots

    def peak_buffers(self, rank: int) -> int:
        live = peak = 0
        for _, event in self.local(rank):
            live += -1 if event.backward else 1
            peak = max(live, peak)
        return peak

    def render(self) -> str:
        rows = [
            "Simulated schedule (unit-duration operations)",
            f"Idle fraction {self.bubble:.2%} over {len(self.ticks)} ticks",
        ]
        for rank in range(self.width):
            labels = [event.label() if (event := row[rank]) else "." for row in self.ticks]
            rows.append(f"PP {rank:2} | " + " ".join(f"{s:>6}" for s in labels))
        return "\n".join(rows)


def _order(stage: int, stages: int, microbatches: int, algorithm: str, train: bool):
    def forward(i):
        return Event(stage, i, False)

    def backward(i):
        return Event(stage, i, True)

    if algorithm == "gpipe" or not train:
        yield from map(forward, range(microbatches))
        if train:
            yield from map(backward, reversed(range(microbatches)))
        return
    warmup = min(microbatches, stages - stage - 1)
    yield from map(forward, range(warmup))
    for i in range(microbatches - warmup):
        yield forward(i + warmup)
        yield backward(i)
    yield from map(backward, range(microbatches - warmup, microbatches))


@lru_cache(maxsize=16)
def plan(
    pp: int, microbatches: int, algorithm: str = "1f1b", chunks: int = 1, train: bool = True
) -> Schedule:
    """Assign ready logical operations to physical workers, one per worker and tick."""
    if min(pp, microbatches, chunks) <= 0 or algorithm not in ("gpipe", "1f1b", "interleaved"):
        raise ValueError("invalid schedule")
    if (algorithm == "interleaved") != (chunks > 1):
        raise ValueError("interleaving requires multiple virtual chunks")
    stages = pp * chunks
    queues = [deque(_order(s, stages, microbatches, algorithm, train)) for s in range(stages)]
    done: set[Event] = set()
    ticks: list[tuple[Event | None, ...]] = []
    prefer_backward = [False] * pp
    while any(queues):
        row: list[Event | None] = []
        for rank in range(pp):
            choices = []
            for stage in range(rank, stages, pp):
                if not queues[stage]:
                    continue
                e = queues[stage][0]
                source = stage + (1 if e.backward else -1)
                if 0 <= source < stages and Event(source, e.micro, e.backward) not in done:
                    continue
                choices.append(e)
            if not choices:
                row.append(None)
                continue
            # Alternate directions when both are ready. Prefer completing older microbatches.
            chosen = min(
                choices,
                key=lambda task: (
                    task.backward != prefer_backward[rank],
                    task.micro,
                    task.stage if task.backward else -task.stage,
                ),
            )
            queues[chosen.stage].popleft()
            prefer_backward[rank] = not chosen.backward
            row.append(chosen)
        if not any(row):
            raise RuntimeError("pipeline dependencies form a cycle")
        done.update(item for item in row if item is not None)
        ticks.append(tuple(row))
    return Schedule(stages, tuple(ticks))
