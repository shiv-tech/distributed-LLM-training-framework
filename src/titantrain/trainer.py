"""The training orchestration layer. All model-parallel work flows through Pipeline."""

from __future__ import annotations

import logging
import math
import os
import random
import signal
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .checkpoint import Checkpoints, restore_random, snapshot
from .config import Config, TrainConfig
from .data.identity import input_identity
from .data.loader import Batch, BatchSource
from .initialization import initialize_stages
from .monitor.events import Events, Profiler
from .monitor.files import atomic_json
from .monitor.trace import region
from .optim.engine import Optimizer
from .optim.precision import LossScaler, autocast, precision_dtype
from .parallel.data import GradientReducer
from .parallel.pipeline import Pipeline
from .parallel.tensor import sync_replicas
from .parallel.topology import Mesh
from .planning import estimate
from .recovery import record_oom, restart_config, single_writer
from .runtime import memory_stats, oom_report

logger = logging.getLogger(__name__)
Callback = Callable[[dict[str, Any]], None]


def learning_rate(t: TrainConfig, updates: int) -> float:
    """Use successful optimizer updates as the schedule clock. Index zero is the first step."""
    if updates < t.warmup:
        return t.lr * (updates + 1) / t.warmup
    if t.decay == "constant":
        return t.lr
    ratio = min(1.0, (updates - t.warmup) / max(1, t.steps - t.warmup - 1))
    factor = 1 - ratio if t.decay == "linear" else (1 + math.cos(math.pi * ratio)) * 0.5
    return t.min_lr + (t.lr - t.min_lr) * factor


@dataclass
class Progress:
    step: int = 0
    cursor: int = 0
    tokens: int = 0
    overflows: int = 0
    best_loss: float = math.inf
    stale: int = 0


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


@contextmanager
def stop_signals() -> Iterator[threading.Event]:
    stop = threading.Event()
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda *_: stop.set())
    try:
        yield stop
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


class Trainer:
    def __init__(
        self,
        cfg: Config,
        mesh: Mesh,
        *,
        callbacks: tuple[Callback, ...] = (),
        store: Checkpoints | None = None,
    ):
        self.cfg = cfg = replace(cfg, parallel=mesh.config)
        self.mesh, self.callbacks = mesh, callbacks
        t, p = cfg.train, cfg.parallel
        if cfg.data.path and t.evaluate_every and not cfg.data.validation:
            raise ValueError("supply an explicit validation split for real training data")
        precision_dtype(t.precision, mesh.device)
        if t.cuda_graph and mesh.device.type != "cuda":
            raise ValueError("training graph replay requires a CUDA device")
        if t.kernel == "triton" and mesh.device.type != "cuda":
            raise ValueError("Triton training requires CUDA")
        if t.kernel == "native":
            if mesh.device.type != "cuda":
                raise ValueError("native training requires CUDA")
            from importlib.util import find_spec

            if find_spec("_titantrain_cuda") is None:
                raise RuntimeError(
                    "build _titantrain_cuda and put the build directory on PYTHONPATH"
                )
        self.inputs = input_identity(cfg.data)
        mesh.agree(
            "model, input or training settings",
            {
                "model": asdict(cfg.model),
                "train": asdict(t) | {"weights": bool(t.weights)},
                "inputs": self.inputs,
                "data": {
                    k: v
                    for k, v in asdict(cfg.data).items()
                    if k not in {"path", "validation", "workers", "prefetch"}
                },
                "resume": cfg.run.resume,
                "checkpoint_every": cfg.run.checkpoint_every,
                "asynchronous": cfg.run.asynchronous,
                "oom_backoff": cfg.run.oom_backoff,
                "s3": cfg.run.s3,
            },
        )
        self._checked_resume = False
        initial_state = None
        if store is not None:
            if cfg.run.resume:
                initial_state = store.restore()
                self._checked_resume = True
            else:
                store.require_fresh(Path(cfg.run.output))
        if initial_state is not None:
            self._validate_resume(initial_state)
        _seed(t.seed)
        self.stages = initialize_stages(
            cfg, mesh, restored=initial_state["model"] if initial_state is not None else None
        )
        self.pipeline = Pipeline(self.stages, mesh, cfg)
        duplicate = None
        if mesh.pp.index and mesh.pp.index == p.pp - 1:
            duplicate = self.stages[str(p.pp * p.chunks - 1)].tied_parameter()
        self.reducer = (
            GradientReducer(self.stages, mesh.dp, p.sync, p.bucket_mb, average=False)
            if p.zero < 2
            else None
        )
        self.optimizer = Optimizer(
            self.stages,
            mesh,
            t.optimizer,
            t.weight_decay,
            fused=t.kernel == "triton",
            duplicate=duplicate,
        )
        self.scaler = LossScaler.from_config(t)
        self.progress = Progress()
        self.stream_seed = t.seed + mesh.dp.index * 10007 + mesh.pp.index * 1009
        if p.sequence:
            self.stream_seed += mesh.tp.index
        _seed(self.stream_seed)
        if initial_state is not None:
            try:
                self.load(initial_state)
            except BaseException:
                self.close()
                raise

    def state(self) -> dict:
        return snapshot(
            self.cfg, self.mesh, self.stages, self.optimizer, self.scaler, asdict(self.progress)
        ) | {"inputs": self.inputs}

    def _validate_resume(self, state: dict) -> Config:
        old = Config.from_dict(state["config"])
        if "inputs" in state and self.inputs != state["inputs"]:
            raise ValueError("dataset or tokenizer content changed since the last checkpoint")
        if (
            old.model != self.cfg.model
            or old.data != self.cfg.data
            or old.batch_size != self.cfg.batch_size
            or old.train.mode != self.cfg.train.mode
            or old.train.seed != self.cfg.train.seed
            or old.train.precision != self.cfg.train.precision
            or old.parallel.sequence != self.cfg.parallel.sequence
            or (
                old.train.mode in {"lora", "qlora"}
                and (old.train.lora_rank, old.train.lora_alpha)
                != (self.cfg.train.lora_rank, self.cfg.train.lora_alpha)
            )
        ):
            raise ValueError(
                "incompatible restart. For a new run, initialize from exported weights"
            )
        return old

    def load(self, state: dict) -> None:
        old = self._validate_resume(state)
        self.stages.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if state["scheduler"]["updates"] != self.optimizer.steps:
            raise ValueError("scheduler and optimizer disagree")
        self.scaler = LossScaler(**state["scaler"])
        self.progress = Progress(**state["progress"])
        self._checked_resume = True
        if old.parallel.dp == self.cfg.parallel.dp:
            restore_random(state["rng"], self.mesh.device)
        else:
            # Dropout streams are intentionally re-keyed on membership changes.
            _seed(self.stream_seed + 104729 * self.progress.step)

    def _count(self, batch: Batch) -> int:
        local = torch.stack([y.ne(-100).sum() for _, y in batch.microbatches]).sum()
        return int(self.mesh.dp.all_reduce(local).item())

    @contextmanager
    def _context(self):
        offload = self.cfg.train.offload_activations and self.mesh.device.type == "cuda"
        storage = torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext()
        with autocast(self.cfg.train, self.mesh.device), storage:
            yield

    def _payload(self) -> int:
        groups = (
            self.mesh.dp,
            self.mesh.tp,
            self.mesh.pp,
            self.mesh.world,
            *self.mesh.channels.values(),
        )
        if self.mesh.endpoints is not None:
            groups += (self.mesh.endpoints,)
        return sum(sum(group.payload.values()) for group in groups)

    def step(self, batch: Batch) -> dict[str, Any]:
        mesh, t = self.mesh, self.cfg.train
        self.stages.train()
        if mesh.device.type == "cuda":
            torch.cuda.synchronize(mesh.device)
            torch.cuda.reset_peak_memory_stats(mesh.device)
        start = time.perf_counter()
        initial_payload = self._payload()
        self.optimizer.zero_grad()
        valid = self._count(batch)
        if not valid:
            raise ValueError("global batch contains no unmasked targets")
        lr = learning_rate(t, self.optimizer.steps)
        # Use sums throughout. Normalize once by every valid token across accumulation and DP.
        subtotal = self.pipeline.run(
            batch.microbatches,
            self.scaler.scale / valid,
            last_backward=self.reducer.arm if self.reducer else self.optimizer.arm,
            context=self._context,
        )
        with region("synchronize"):
            if self.reducer:
                self.reducer.finish()
            grads = self.optimizer.prepare()
            sync_replicas(self.stages, mesh.tp, mesh.device, self.optimizer.gradient)
            self.pipeline.sync_tied_gradients(self.optimizer.gradient)
            mean = mesh.dp.all_reduce(subtotal) / valid
        with region("optimizer"):
            ok, norm = self.scaler.unscale_and_clip(grads, mesh, t.clip, mean)
            if ok:
                self.optimizer.step(lr)
            else:
                self.progress.overflows += 1
        self.progress.step += 1
        self.progress.tokens += valid
        self.progress.cursor += batch.consumed
        if mesh.device.type == "cuda":
            torch.cuda.synchronize(mesh.device)
        elapsed = torch.tensor(
            [time.perf_counter() - start], device=mesh.device, dtype=torch.float64
        )
        seconds = mesh.world.all_reduce(elapsed, torch.distributed.ReduceOp.MAX).item()
        stats = self.pipeline.stats
        memory = memory_stats(mesh.device)
        partition = self.optimizer.partition
        graph = self.pipeline.graph
        return {
            "step": self.progress.step,
            "updates": self.optimizer.steps,
            "loss": mean.item(),
            "tokens": self.progress.tokens,
            "valid_tokens": valid,
            "cursor": self.progress.cursor,
            "lr": lr,
            "grad_norm": norm,
            "loss_scale": self.scaler.scale,
            "skipped": not ok,
            "step_seconds": seconds,
            "tokens_per_second": valid / seconds,
            "pp_wait_fraction": stats.wait_fraction,
            "pp_wait_seconds": stats.wait_seconds,
            "pp_elapsed_seconds": stats.elapsed_seconds,
            **(stats.timer.report() if stats.timer else {}),
            "pp_peak_buffers": stats.peak_buffers,
            "pp_simulated_idle": stats.simulated_idle_fraction,
            "graph_replays": graph.replays if graph else 0,
            "eager_microbatches": graph.eager if graph else len(batch.microbatches),
            **(
                {
                    "grad_buckets": len(partition.buckets),
                    "grad_buckets_in_backward": partition.launched_in_backward,
                }
                if partition is not None
                else {}
            ),
            "payload_bytes": self._payload() - initial_payload,
            **memory,
        }

    @torch.no_grad()
    def evaluate(self, source: BatchSource | None = None) -> dict[str, float]:
        self.stages.eval()
        source = source or BatchSource(self.cfg, self.mesh, validation=True)
        total = torch.zeros((), device=self.mesh.device)
        count = 0
        try:
            for _ in range(self.cfg.train.eval_batches):
                try:
                    batch = source.next()
                except StopIteration:
                    break
                count += self._count(batch)
                total += self.pipeline.run(batch.microbatches, train=False, context=self._context)
                if not source.stream and source.cursor >= source.size:
                    break
            if not count:
                raise ValueError("no validation targets")
            value = self.mesh.dp.all_reduce(total).item() / count
            return {
                "validation_loss": value,
                "perplexity": math.exp(value) if value < 700 else math.inf,
            }
        finally:
            self.stages.train()

    def fit(self, store: Checkpoints, events: Events, stop: threading.Event) -> Progress:
        cfg, mesh = self.cfg, self.mesh
        if cfg.run.resume and not self._checked_resume:
            state = store.restore()
            if state is not None:
                self.load(state)
                del state
        progress = self.progress
        if mesh.rank == 0:
            atomic_json(Path(cfg.run.output) / "inputs.json", self.inputs)
        source = BatchSource(cfg, mesh, progress.cursor)
        events.status("running", step=progress.step)
        profile = Profiler(cfg, mesh)
        interrupted = False
        try:
            while progress.step < cfg.train.steps:
                tick = time.perf_counter()
                with region("input"):
                    batch = source.next()
                load_seconds = time.perf_counter() - tick
                row = self.step(batch)
                row.update(data_seconds=load_seconds, first_sample=batch.ids[0])
                if "peak_allocated" in row:
                    peak = row["peak_allocated"]
                    row.update(
                        estimated_peak=events.plan.total,
                        memory_error_bytes=events.plan.total - peak,
                        memory_error_fraction=(events.plan.total - peak) / peak if peak else None,
                    )
                if cfg.train.evaluate_every and progress.step % cfg.train.evaluate_every == 0:
                    with region("validation"):
                        row.update(self.evaluate())
                    if row["validation_loss"] < progress.best_loss:
                        progress.best_loss = row["validation_loss"]
                        progress.stale = 0
                    else:
                        progress.stale += 1
                events.emit(row)
                for callback in self.callbacks:
                    callback(row.copy())
                profile.step()
                stop_requested = stop.is_set() or (
                    mesh.rank == 0 and (Path(cfg.run.output) / ".stop").is_file()
                )
                # Publish a completed snapshot promptly without blocking on unfinished I/O.
                # Piggyback readiness on the existing distributed termination vote.
                flags = torch.tensor([int(stop_requested), int(store.writing)], device=mesh.device)
                requests, writers = mesh.world.all_reduce(flags).tolist()
                interrupted = bool(requests)
                if not writers:
                    store.finish()
                early = bool(cfg.train.patience and progress.stale >= cfg.train.patience)
                interval = cfg.run.checkpoint_every
                if interrupted or (
                    interval
                    and (progress.step % interval == 0 or early or progress.step == cfg.train.steps)
                ):
                    store.save(progress.step, self.state(), cfg.run.asynchronous)
                if interrupted or early:
                    break
            store.finish()
            events.status(
                "interrupted" if interrupted else "completed",
                step=progress.step,
                checkpoint=store.last_tag,
                tokens=progress.tokens,
                updates=self.optimizer.steps,
            )
            return progress
        finally:
            profile.close()

    def close(self):
        self.optimizer.close()
        if self.reducer:
            self.reducer.close()


@contextmanager
def execution_policy(cfg: Config) -> Iterator[None]:
    """Apply the same determinism policy to the CLI's training and measurement paths."""
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    added_workspace = cfg.train.deterministic and "CUBLAS_WORKSPACE_CONFIG" not in os.environ
    try:
        if cfg.train.deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)
        yield
    finally:
        if added_workspace:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def train(cfg: Config, callbacks: tuple[Callback, ...] = ()) -> Progress:
    """One torchrun worker. Failure exits the group so the supervisor can restart all peers."""
    with (
        execution_policy(cfg),
        Mesh.start(cfg.parallel, cfg.train.device) as mesh,
        stop_signals() as stop,
        single_writer(cfg, mesh),
    ):
        cfg = restart_config(replace(cfg, parallel=mesh.config), mesh)
        if mesh.rank == 0:
            print(
                f"TitanTrain  parameters={cfg.model.parameters():,}  "
                f"world={mesh.world.size}  batch={cfg.batch_size}  "
                f"estimated_peak_bytes={estimate(cfg).total}",
                flush=True,
            )
        events = None
        trainer = None
        try:
            with Checkpoints(
                Path(cfg.run.output) / "checkpoints", mesh, cfg.run.keep, cfg.run.s3
            ) as store:
                trainer = Trainer(cfg, mesh, callbacks=callbacks, store=store)
                events = Events(cfg, mesh)
                return trainer.fit(store, events, stop)
        except (torch.OutOfMemoryError, MemoryError):
            try:
                suggestion = record_oom(cfg, mesh.rank)
                if events is not None:
                    events.status("out_of_memory", retry_micro_batch=suggestion)
                oom_report(mesh.device, Path(cfg.run.output))
            except Exception:
                logger.exception("could not persist allocation failure diagnostics")
            raise
        except BaseException as exc:
            if events is not None:
                events.status("failed", error=type(exc).__name__)
            raise
        finally:
            if trainer:
                trainer.close()
            if events is not None:
                events.close()
