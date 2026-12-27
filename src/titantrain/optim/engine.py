"""FP32 master updates with optional DP sharding, packed collectives and host states."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn

from ..parallel.data import bucket_plan
from ..parallel.tensor import shard_axis
from ..parallel.topology import Mesh
from .gradients import GradientShards
from .offload import MappedMoments
from .shard import Layout, local_part


@torch.no_grad()
def update(
    weight: Tensor,
    grad: Tensor,
    state: dict[str, Tensor],
    *,
    kind: str,
    step: int,
    lr: float,
    decay: float,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    fused: bool = False,
) -> None:
    """Update one FP32 weight (or flat shard) in place. Step numbering begins at one."""
    if kind not in {"sgd", "adam", "adamw"} or step <= 0:
        raise ValueError("invalid optimizer or step")
    if kind != "adamw" and decay:
        grad = grad.add(weight, alpha=decay)
    if kind == "sgd":
        weight.add_(grad, alpha=-lr)
        return
    b1, b2 = betas
    if not state:
        state.update(m=torch.zeros_like(weight), v=torch.zeros_like(weight))
    m, v = state["m"], state["v"]
    if fused and weight.is_cuda and kind == "adamw":
        from ..kernels.triton_ops import adamw

        adamw(weight, grad, m, v, step, lr, decay, b1, b2, eps)
        return
    if kind == "adamw":
        weight.mul_(1 - lr * decay)
    m.lerp_(grad, 1 - b1)
    v.mul_(b2).addcmul_(grad, grad, value=1 - b2)
    denom = v.sqrt().div_((1 - b2**step) ** 0.5).add_(eps)
    weight.addcdiv_(m, denom, value=-lr / (1 - b1**step))


@dataclass
class Slot:
    name: str
    param: nn.Parameter
    weight: Tensor
    unique: bool
    state: dict[str, Tensor] = field(default_factory=dict)
    grad: Tensor | None = None


class Optimizer:
    """Stage 0 consumes sums, stage 1 owns state, stage 2 owns gradients, stage 3 owns all."""

    def __init__(
        self,
        module: nn.Module,
        mesh: Mesh,
        kind: str = "adamw",
        decay: float = 0.1,
        *,
        fused: bool = False,
        duplicate: nn.Parameter | None = None,
    ):
        self.module, self.mesh, self.kind, self.decay = module, mesh, kind, decay
        self.stage, self.steps, self.fused = mesh.config.zero, 0, fused
        if kind not in {"sgd", "adam", "adamw"} or (self.stage and kind != "adamw"):
            raise ValueError("invalid optimizer choice for sharding stage")
        self.slots: dict[nn.Parameter, Slot] = {}
        for name, p in module.named_parameters():
            if not p.requires_grad:
                continue
            if p.dtype != torch.float32 or (self.stage == 3 and not hasattr(p, "_tt_shape")):
                raise ValueError("expected FP32 parameters with the configured sharding layout")
            unique = (
                (self.stage != 0 or mesh.dp.index == 0)
                and (shard_axis(p) is not None or mesh.tp.index == 0)
                and p is not duplicate
            )
            weight = (
                local_part(p.detach(), mesh.dp) if self.stage in (1, 2) else p.detach().view(-1)
            )
            self.slots[p] = Slot(name, p, weight, unique)
        if not self.slots:
            raise ValueError("optimizer has no trainable weights")
        capacity = max(1, int(mesh.config.bucket_mb * 1024**2))
        self.buckets = bucket_plan(list(self.slots), "bucket", capacity)
        self.partition = GradientShards(self.buckets, mesh.dp) if self.stage == 2 else None
        self.moments = None
        if mesh.config.nvme_dir:
            if self.kind == "sgd":
                raise ValueError("plain SGD has no moments to offload")
            self.moments = MappedMoments(
                mesh.config.nvme_dir,
                mesh.rank,
                {s.name: s.weight.numel() for s in self.slots.values()},
            )
        self.ready = False

    def close(self) -> None:
        if self.partition is not None:
            self.partition.close()
        if self.moments is not None:
            for slot in self.slots.values():
                slot.state = {}
            self.moments.close()

    def zero_grad(self) -> None:
        self.module.zero_grad(set_to_none=True)
        for slot in self.slots.values():
            slot.grad = None
        self.ready = False

    def arm(self) -> None:
        """Allow stage 2 to release completed buckets in the final backward."""
        if (
            self.partition is not None
            and self.mesh.dp.size > 1
            and self.mesh.config.sync == "async"
        ):
            self.partition.arm()

    def gradient(self, p: nn.Parameter) -> Tensor | None:
        """Gradients used for TP and tied endpoint sums after prepare()."""
        if self.partition is None:
            return p.grad
        return self.slots[p].grad if p in self.slots else None

    @torch.no_grad()
    def prepare(self) -> list[tuple[Tensor, bool]]:
        """Drain outstanding reductions before issuing other DP or world collectives."""
        if self.ready:
            raise RuntimeError("gradients already prepared")
        if self.partition is not None:
            owners, missing = self.partition.finish()
            for p, grad in owners.items():
                self.slots[p].grad = grad
        else:
            missing = any(p.grad is None for p in self.slots)
        bad = torch.tensor(int(missing), device=self.mesh.device)
        if self.mesh.world.all_reduce(bad).item():
            raise RuntimeError("unused trainable parameter detected")
        if self.partition is None:
            for p, slot in self.slots.items():
                assert p.grad is not None
                slot.grad = local_part(p.grad, self.mesh.dp) if self.stage == 1 else p.grad.view(-1)
        self.ready = True
        return [(s.grad, s.unique) for s in self.slots.values() if s.grad is not None]

    @torch.no_grad()
    def step(self, lr: float) -> None:
        if not self.ready:
            raise RuntimeError("call prepare before step")
        self.steps += 1
        for bucket in self.buckets:
            for p in bucket:
                slot = self.slots[p]
                assert slot.grad is not None
                host = self.mesh.config.host_optimizer
                weight = slot.weight.cpu() if host else slot.weight
                grad = slot.grad.to(weight.device)
                if self.moments is not None and not slot.state:
                    slot.state = self.moments.views(slot.name)
                update(
                    weight,
                    grad,
                    slot.state,
                    kind=self.kind,
                    step=self.steps,
                    lr=lr,
                    decay=self.decay,
                    fused=self.fused,
                )
                if weight is not slot.weight:
                    slot.weight.copy_(weight)
            if self.stage in (1, 2) and self.mesh.dp.size > 1:
                dp = self.mesh.dp
                layout = Layout(tuple(p.shape for p in bucket), dp.size)
                packed = torch.cat([local_part(p, dp, pad=True) for p in bucket])
                for p, data in zip(bucket, layout.unpack(dp.all_gather(packed)), strict=True):
                    p.copy_(data)
        self.ready = False

    def state_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "kind": self.kind,
            "zero": self.stage,
            "states": {s.name: s.state for s in self.slots.values()},
        }

    def load_state_dict(self, data: dict[str, Any]) -> None:
        if data["kind"] != self.kind or data["zero"] != self.stage:
            raise ValueError("incompatible optimizer checkpoint")
        self.steps = data["steps"]
        for slot in self.slots.values():
            values = data["states"][slot.name]
            device = torch.device("cpu") if self.mesh.config.host_optimizer else slot.weight.device
            keys = {"m", "v"} if self.steps and self.kind != "sgd" else set()
            if values.keys() != keys or any(
                v.shape != slot.weight.shape or v.dtype != torch.float32 for v in values.values()
            ):
                raise ValueError(f"invalid optimizer state for {slot.name}")
            if self.moments is not None and values:
                slot.state = self.moments.views(slot.name)
                for name, tensor in values.items():
                    slot.state[name].copy_(tensor)
            else:
                slot.state = {k: v.to(device) for k, v in values.items()}
