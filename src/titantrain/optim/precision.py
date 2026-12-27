"""Explicit precision policy with a rank-consistent loss scale."""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch import Tensor

from ..config import TrainConfig
from ..parallel.topology import Mesh


def precision_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "fp8":
        from ..kernels.fp8 import available

        if not available(device):
            raise ValueError("FP8 training requires NVIDIA SM90 or newer and Triton")
        # Projection operands are quantized explicitly. All other autocast work uses BF16.
        return torch.bfloat16
    if name == "fp16" and device.type != "cuda":
        raise ValueError("fp16 AMP requires CUDA. For CPU use fp32 or bf16")
    if (
        name == "bf16"
        and device.type == "cuda"
        and not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise ValueError("native BF16 is unavailable. Select fp16 or fp32")
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[name]


def autocast(cfg: TrainConfig, device: torch.device):
    dtype = precision_dtype(cfg.precision, device)
    if dtype == torch.float32:
        return nullcontext()
    # Re-enter per microbatch. Never cache stage-3 temporary parameter casts across gathers.
    return torch.autocast(device.type, dtype=dtype, cache_enabled=False)


@dataclass
class LossScaler:
    scale: float = 1.0
    dynamic: bool = False
    good_steps: int = 0
    interval: int = 2000

    @classmethod
    def from_config(cls, cfg: TrainConfig) -> LossScaler:
        scale = cfg.loss_scale or (65536.0 if cfg.precision == "fp16" else 1.0)
        return cls(scale, cfg.dynamic_scale and cfg.precision == "fp16")

    def update(self, finite: bool) -> None:
        if not self.dynamic:
            return
        self.good_steps = self.good_steps + 1 if finite else 0
        if not finite:
            self.scale = max(2.0**-24, self.scale / 2)
        elif self.good_steps >= self.interval:
            self.scale = min(2.0**24, self.scale * 2)
            self.good_steps = 0

    @torch.no_grad()
    def unscale_and_clip(
        self,
        gradients: list[tuple[Tensor, bool]],
        mesh: Mesh,
        clip: float,
        loss: Tensor | None = None,
    ) -> tuple[bool, float]:
        """The bool indicates a unique slice for norm accounting. Check all replicas for overflow."""
        stats = torch.zeros(2, dtype=torch.float64, device=mesh.device)
        if loss is not None:
            stats[0].add_((~torch.isfinite(loss.detach())).to(mesh.device))
        # Separate overflow signal protects against a non-finite gradient in an uncounted replica.
        for grad, unique in gradients:
            if self.scale != 1:
                grad.div_(self.scale)
            norm = torch.linalg.vector_norm(grad, dtype=torch.float32)
            stats[0].add_((~torch.isfinite(norm)).to(mesh.device))
            if unique:
                stats[1].add_(norm.double().square().to(mesh.device))
        failures, squared = mesh.world.all_reduce(stats).tolist()
        finite = failures == 0 and math.isfinite(squared)
        total = math.sqrt(squared) if finite else float("inf")
        if finite and clip and total > clip:
            factor = clip / (total + 1e-6)
            for grad, _ in gradients:
                grad.mul_(factor)
        self.update(finite)
        return finite, total
