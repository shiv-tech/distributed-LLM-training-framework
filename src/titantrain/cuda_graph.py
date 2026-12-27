"""Single-device CUDA Graphs for the decoder's forward, loss and backward."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager

import torch
from torch import Tensor, nn

from .monitor.trace import region

Context = Callable[[], AbstractContextManager]


class TrainingGraph:
    """Capture a full microbatch once. Replay adds to stable, FP32 leaf gradients.

    The caller clears gradients with set_to_none=True between effective batches.
    Clipping, loss scaling decisions, optimizer state and evaluation stay eager.
    """

    def __init__(
        self,
        module: nn.Module,
        criterion: nn.Module,
        batch_shape: tuple[int, int],
        device: torch.device,
    ):
        if device.type != "cuda":
            raise ValueError("training graph replay requires a CUDA device")
        self.device = (
            torch.device("cuda", torch.cuda.current_device()) if device.index is None else device
        )
        self.module = module
        self.criterion = criterion
        self.shape = batch_shape
        self.params = tuple(p for p in module.parameters() if p.requires_grad)
        self.gradients: tuple[Tensor, ...] = ()
        self.graph: torch.cuda.CUDAGraph | None = None
        self.replays = self.eager = 0

    def _signature(self) -> tuple:
        return tuple(
            (id(t), t.data_ptr(), tuple(t.shape), t.stride(), t.dtype, t.requires_grad)
            for t in (*self.module.parameters(), *self.module.buffers())
        )

    def _step(self, x: Tensor, y: Tensor, scale: float | Tensor, context: Context) -> Tensor:
        with torch.enable_grad(), context():
            loss = self.criterion(self.module(x), y).sum()
        (loss * scale).backward()
        return loss.detach()

    def _capture(self, x: Tensor, y: Tensor, context: Context) -> None:
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        # Dry runs must not consume randomness that belongs to training or a restart.
        with torch.random.fork_rng(devices=[self.device.index]), torch.cuda.stream(stream):
            self.tokens = x.contiguous().clone()
            self.targets = y.contiguous().clone()
            self.multiplier = torch.ones((), device=self.device, dtype=torch.float32)
            for _ in range(3):
                self.module.zero_grad(set_to_none=True)
                self._step(self.tokens, self.targets, self.multiplier, context)
            if any(p.grad is None for p in self.params):
                raise RuntimeError("unused trainable parameter in graph warmup")
            # Existing leaf gradients make autograd capture in-place adds. They
            # remain owned by this object even when zero_grad detaches the leaves.
            self.gradients = tuple(p.grad for p in self.params if p.grad is not None)
            self.module.zero_grad(set_to_none=False)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.loss = self._step(self.tokens, self.targets, self.multiplier, context)
            if any(p.grad is not g for p, g in zip(self.params, self.gradients, strict=True)):
                raise RuntimeError("capture replaced a gradient buffer")
            self.storage = self._signature()
            self.graph = graph
        current.wait_stream(stream)

    def accumulate(
        self,
        batches: list[tuple[Tensor, Tensor]],
        multiplier: float | Tensor,
        last_backward: Callable[[], None] | None,
        context: Context,
    ) -> Tensor:
        """Return the unscaled loss sum, using eager execution for short microbatches."""
        if not batches or not self.module.training:
            raise ValueError("training graph expects a nonempty training batch")
        if any(p.grad is not None for p in self.params):
            raise RuntimeError("clear gradients with set_to_none=True before each graph step")
        for x, y in batches:
            if (
                x.device != self.device
                or y.device != self.device
                or x.shape != y.shape
                or x.dtype != torch.long
                or y.dtype != torch.long
            ):
                raise ValueError("graph inputs must be matching long tensors on the worker GPU")
        self.replays = self.eager = 0
        with torch.cuda.device(self.device):
            if self.graph is None and batches[0][0].shape == self.shape:
                self._capture(*batches[0], context)
            if self.graph is not None:
                if self._signature() != self.storage:
                    raise RuntimeError("captured model storage changed. Create a new trainer")
                for p, grad in zip(self.params, self.gradients, strict=True):
                    p.grad = grad
                torch._foreach_zero_(self.gradients)
                if isinstance(multiplier, Tensor):
                    self.multiplier.copy_(multiplier)
                else:
                    self.multiplier.fill_(multiplier)
            total = torch.zeros((), device=self.device, dtype=torch.float32)
            for i, (x, y) in enumerate(batches):
                if last_backward is not None and i == len(batches) - 1:
                    last_backward()
                if self.graph is not None and x.shape == self.shape:
                    with region("cuda_graph"):
                        self.tokens.copy_(x)
                        self.targets.copy_(y)
                        self.graph.replay()
                        # Consume before replay can overwrite this graph-owned output.
                        total.add_(self.loss)
                    self.replays += 1
                else:
                    total.add_(self._step(x, y, multiplier, context))
                    self.eager += 1
            return total
