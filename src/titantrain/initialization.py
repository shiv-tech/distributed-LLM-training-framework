"""Build local workers from seeded parameters, portable weights or an owned training shard."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from zipfile import is_zipfile

import torch
from torch import Tensor, nn

from .adapters import inject_lora
from .config import Config, ModelConfig
from .data.identity import file_hash
from .model import DecoderStage, rotary_tables
from .optim.shard import ParameterShards, local_part
from .parallel.pipeline import make_stages
from .parallel.tensor import load_full_weights, weight_slice
from .parallel.topology import Mesh
from .quantization import FIELDS, compress_projections, pack


def _portable(cfg: Config, mesh: Mesh) -> dict[str, Tensor]:
    path = Path(cfg.train.weights)
    if mesh.world.size > 1:
        # Different base files could silently produce a mix of models after partitioning.
        mesh.agree("portable weights", {"sha256": file_hash(path, "full")})
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=is_zipfile(path))
    if ModelConfig(**payload["config"]) != cfg.model:
        raise ValueError("model configuration differs from portable weights")
    weights = payload["weights"]
    if cfg.model.tie_embeddings:
        first, last = weights["embedding.tokens.weight"], weights["output.head.weight"]
        if not first.is_set_to(last) and not torch.equal(first, last):
            raise ValueError("portable weights disagree on the tied embedding")
    return weights


@dataclass
class _StageSource:
    """Resolve one logical tensor at a time. Never hold a dense initialized stage."""

    stage: DecoderStage
    mesh: Mesh
    seed: int
    weights: dict[str, Tensor] | None
    restored: dict[str, Tensor] | None

    def _logical(self, name: str, parameter: nn.Parameter) -> Tensor:
        if not parameter.is_meta:  # Newly injected low-rank adapters already have local values.
            return parameter.detach()
        if self.weights is not None:
            return weight_slice(
                name.replace(".base.", "."), parameter, self.weights, self.mesh.tp
            ).float()
        return self.stage.initial_value(name, parameter, self.seed)

    def owned(self, name: str, parameter: nn.Parameter) -> Tensor:
        if self.restored is not None:
            return self.restored[f"{self.stage.stage}.{name}"]
        value = self._logical(name, parameter)
        return local_part(value.contiguous(), self.mesh.dp, pad=True)

    def packed(self, name: str, layer: nn.Linear) -> tuple[Tensor, ...]:
        if self.restored is not None:
            prefix = f"{self.stage.stage}.{name}"
            return tuple(self.restored[f"{prefix}.{field}"] for field in FIELDS)
        return pack(self._logical(name + ".weight", layer.weight))

    def bind(self, executor: ParameterShards, quantized: bool) -> None:
        if quantized:
            compress_projections(self.stage, provider=self.packed)
        model = self.stage.cfg
        if model.position == "rope":
            # All blocks on this stage use the same read-only positional tables.
            cos, sin = rotary_tables(model.context, model.head_dim, model.rope_theta)
            cos, sin = cos.to(self.mesh.device), sin.to(self.mesh.device)
            for block in self.stage.blocks.values():
                block.attention.cos, block.attention.sin = cos, sin
        executor.attach(self.stage, source=self.owned)


@torch.no_grad()
def initialize_stages(cfg: Config, mesh: Mesh, restored: dict | None = None) -> nn.ModuleDict:
    """Allocate stage-3 ownership directly from a metadata-only decoder description."""
    t = cfg.train
    sharded = cfg.parallel.zero == 3
    weights = _portable(cfg, mesh) if t.weights and restored is None else None
    with torch.device("meta") if sharded else nullcontext():
        stages = make_stages(cfg, mesh)
    if weights is not None and not sharded:
        for stage in stages.values():
            load_full_weights(stage, weights, mesh.tp)
    if t.mode in {"lora", "qlora"}:
        inject_lora(stages, t.lora_rank, t.lora_alpha, t.seed)
    if t.precision == "fp8":
        from .kernels.fp8 import enable

        enable(stages)
    if sharded:
        executor = ParameterShards(mesh)
        for stage in stages.values():
            source = _StageSource(stage, mesh, t.seed, weights, restored)
            source.bind(executor, t.mode == "qlora")
    else:
        if t.mode == "qlora":
            compress_projections(stages)
            for stage in stages.values():
                stage.place(mesh.device)
        mesh.broadcast_model(stages)
    return stages
