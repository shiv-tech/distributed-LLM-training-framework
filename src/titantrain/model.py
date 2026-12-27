"""A pre-normalized decoder. The single-process model is also a one-stage pipeline."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig
from .kernels.api import run
from .parallel.comm import Group
from .parallel.tensor import (
    ColumnParallelLinear,
    ParallelCrossEntropy,
    RowParallelLinear,
    VocabParallelEmbedding,
    expand_input,
    gather,
    mark,
    scatter,
    shard_axis,
    split,
)


def rotary_tables(context: int, dim: int, theta: float) -> tuple[Tensor, Tensor]:
    angles = torch.outer(
        torch.arange(context, dtype=torch.float32),
        theta ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim),
    )
    return angles.cos(), angles.sin()


class Normalization(nn.Module):
    def __init__(self, cfg: ModelConfig, sequence: bool, backend: str):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(cfg.dim))
        self.bias = nn.Parameter(torch.zeros(cfg.dim)) if cfg.norm == "layer" else None
        self.eps, self.backend = cfg.eps, backend
        mark(self.weight, partial=sequence)
        mark(self.bias, partial=sequence)

    def forward(self, x: Tensor) -> Tensor:
        if self.bias is not None:
            backend = "torch" if self.backend == "native" else self.backend
            return run("layer_norm", x, self.weight, self.bias, eps=self.eps, backend=backend)
        return run("rms_norm", x, self.weight, eps=self.eps, backend=self.backend)


class ParallelSelfAttention(nn.Module):
    def __init__(
        self, cfg: ModelConfig, group: Group, sequence: bool = False, backend: str = "torch"
    ):
        super().__init__()
        self.cfg, self.group, self.sequence, self.backend = cfg, group, sequence, backend
        self.heads = cfg.heads // group.size
        self.kv_heads = max(1, cfg.kv_heads // group.size)
        self.q = ColumnParallelLinear(cfg.dim, cfg.dim, group, cfg.bias)
        self.replicate_kv = cfg.kv_heads < group.size
        if self.replicate_kv:
            # MQA or a small GQA group. Each TP rank consumes one head of common projections.
            self.k = nn.Linear(cfg.dim, cfg.kv_heads * cfg.head_dim, cfg.bias)
            self.v = nn.Linear(cfg.dim, cfg.kv_heads * cfg.head_dim, cfg.bias)
            for p in (*self.k.parameters(), *self.v.parameters()):
                mark(p, partial=True)
        else:
            self.k = ColumnParallelLinear(cfg.dim, cfg.kv_heads * cfg.head_dim, group, cfg.bias)
            self.v = ColumnParallelLinear(cfg.dim, cfg.kv_heads * cfg.head_dim, group, cfg.bias)
        self.out = RowParallelLinear(cfg.dim, cfg.dim, group, cfg.bias, sequence=sequence)
        if cfg.position == "rope":
            cos, sin = rotary_tables(cfg.context, cfg.head_dim, cfg.rope_theta)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        x = expand_input(x, self.group, self.sequence)
        b, s, _ = x.shape
        h = self.cfg.head_dim
        q = self.q(x, expanded=True).view(b, s, self.heads, h).transpose(1, 2)
        if self.replicate_kv:
            head = self.group.index * self.cfg.kv_heads // self.group.size
            k, v = (layer(x).narrow(-1, head * h, h) for layer in (self.k, self.v))
        else:
            k, v = (layer(x, expanded=True) for layer in (self.k, self.v))
        k = k.view(b, s, self.kv_heads, h).transpose(1, 2)
        v = v.view(b, s, self.kv_heads, h).transpose(1, 2)
        if self.cfg.position == "rope":
            cos, sin = self.cos[:s], self.sin[:s]
            backend = "torch" if self.backend == "native" else self.backend
            q = run("rope", q, cos, sin, backend=backend)
            k = run("rope", k, cos, sin, backend=backend)
        if self.backend == "triton":
            y = run("tiled_attention", q, k, v, window=self.cfg.window, backend="triton")
        else:
            mask = None
            if self.cfg.window:
                pos = torch.arange(s, device=x.device)
                distance = pos[:, None] - pos
                mask = (distance >= 0) & (distance < self.cfg.window)
            if self.heads != self.kv_heads:
                reps = self.heads // self.kv_heads
                k, v = k.repeat_interleave(reps, dim=1), v.repeat_interleave(reps, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return self.out(y.transpose(1, 2).reshape(b, s, -1))


class ParallelMLP(nn.Module):
    def __init__(
        self, cfg: ModelConfig, group: Group, sequence: bool = False, backend: str = "torch"
    ):
        super().__init__()
        self.group, self.sequence, self.backend = group, sequence, backend
        self.up = ColumnParallelLinear(cfg.dim, cfg.hidden, group, cfg.bias)
        self.gate = (
            ColumnParallelLinear(cfg.dim, cfg.hidden, group, cfg.bias)
            if cfg.activation == "swiglu"
            else None
        )
        self.down = RowParallelLinear(cfg.hidden, cfg.dim, group, cfg.bias, sequence=sequence)

    def forward(self, x: Tensor) -> Tensor:
        x = expand_input(x, self.group, self.sequence)
        up = self.up(x, expanded=True)
        hidden = (
            run("swiglu", self.gate(x, expanded=True), up, backend=self.backend)
            if self.gate is not None
            else run("gelu", up, backend="torch" if self.backend == "native" else self.backend)
        )
        return self.down(hidden)


class DecoderBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, group: Group, sequence: bool, backend: str):
        super().__init__()
        self.pre_attention = Normalization(cfg, sequence, backend)
        self.attention = ParallelSelfAttention(cfg, group, sequence, backend)
        self.pre_mlp = Normalization(cfg, sequence, backend)
        self.mlp = ParallelMLP(cfg, group, sequence, backend)
        self.dropout = nn.Dropout(cfg.dropout)
        self.native_residual = backend == "native"

    def residual(self, x: Tensor, branch: Tensor) -> Tensor:
        y = self.dropout(branch)
        return run("add", x, y, backend="native") if self.native_residual else x + y

    def forward(self, x: Tensor) -> Tensor:
        x = self.residual(x, self.attention(self.pre_attention(x)))
        return self.residual(x, self.mlp(self.pre_mlp(x)))


class InputEmbedding(nn.Module):
    def __init__(self, cfg: ModelConfig, group: Group, sequence: bool):
        super().__init__()
        self.tokens = VocabParallelEmbedding(cfg.vocab_size, cfg.dim, group)
        self.positions = nn.Embedding(cfg.context, cfg.dim) if cfg.position == "learned" else None
        self.dropout = nn.Dropout(cfg.dropout)
        self.group, self.sequence = group, sequence

    def forward(self, tokens: Tensor) -> Tensor:
        x = self.tokens(tokens)
        if self.positions is not None:
            x = x + self.positions(torch.arange(tokens.size(1), device=tokens.device))
        if self.sequence:
            x = scatter(x, self.group, 1)
        return self.dropout(x)


class OutputProjection(nn.Module):
    def __init__(self, cfg: ModelConfig, group: Group, sequence: bool, backend: str):
        super().__init__()
        self.norm = Normalization(cfg, sequence, backend)
        self.head = ColumnParallelLinear(cfg.dim, cfg.vocab_size, group, sequence=sequence)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.norm(x))


def layer_range(depth: int, stages: int, stage: int) -> range:
    if not 0 <= stage < stages <= depth:
        raise ValueError("each logical stage must own at least one block")
    q, extra = divmod(depth, stages)
    start = stage * q + min(stage, extra)
    return range(start, start + q + (stage < extra))


class DecoderStage(nn.Module):
    def __init__(
        self,
        cfg: ModelConfig,
        group: Group | None = None,
        *,
        stage: int = 0,
        stages: int = 1,
        sequence: bool = False,
        seed: int = 42,
        recompute: int = 0,
        backend: str = "torch",
    ):
        super().__init__()
        group = group or Group()
        self.cfg, self.group, self.stage, self.stages = cfg, group, stage, stages
        self.sequence, self.recompute = sequence, recompute
        self.embedding = InputEmbedding(cfg, group, sequence) if stage == 0 else None
        self.blocks = nn.ModuleDict(
            {
                str(i): DecoderBlock(cfg, group, sequence, backend)
                for i in layer_range(cfg.layers, stages, stage)
            }
        )
        self.output = (
            OutputProjection(cfg, group, sequence, backend) if stage == stages - 1 else None
        )
        if cfg.tie_embeddings and self.embedding is not None and self.output is not None:
            self.output.head.weight = self.embedding.tokens.weight
        self.executor: Callable[..., Tensor] | None = None
        self.initialize(seed)

    @torch.no_grad()
    def initialize(self, seed: int) -> None:
        """Initialize by logical name so a partition is a slice of the same unpartitioned model."""
        for name, param in self.named_parameters():
            if not param.is_meta:
                self.initial_value(name, param, seed)

    @torch.no_grad()
    def initial_value(self, name: str, param: nn.Parameter, seed: int) -> Tensor:
        """Fill an existing tensor, or resolve an isolated metadata-only tensor on CPU."""
        device = torch.device("cpu") if param.is_meta else param.device
        if param.ndim == 1:
            out = torch.empty_like(param, device=device) if param.is_meta else param
            return out.fill_(0 if name.endswith("bias") else 1)
        if self.cfg.tie_embeddings and name == "output.head.weight":
            name = "embedding.tokens.weight"
        key = hashlib.blake2b(f"{seed}:{name}".encode(), digest_size=8).digest()
        generator = torch.Generator(device=device).manual_seed(int.from_bytes(key, "little"))
        std = (
            0.02 / math.sqrt(2 * self.cfg.layers)
            if name.endswith(("out.weight", "down.weight"))
            else 0.02
        )
        axis = shard_axis(param)
        if axis is not None and self.group.size > 1:
            full_shape = list(param.shape)
            full_shape[axis] *= self.group.size
            full = param.new_empty(full_shape, device=device).normal_(std=std, generator=generator)
            value = split(full, self.group, axis)
            return value if param.is_meta else param.copy_(value)
        out = torch.empty_like(param, device=device) if param.is_meta else param
        return out.normal_(std=std, generator=generator)

    def place(self, device: torch.device) -> None:
        # PyTorch may create new Parameter objects across device types. Reapply layouts and ties.
        metadata = {
            name: (shard_axis(p), getattr(p, "_tt_partial", False))
            for name, p in self.named_parameters(remove_duplicate=False)
        }
        self.to(device)
        if self.cfg.tie_embeddings and self.embedding is not None and self.output is not None:
            self.output.head.weight = self.embedding.tokens.weight
        for name, p in self.named_parameters():
            axis, partial = metadata[name]
            mark(p, axis, partial=partial)

    def units(self) -> list[nn.Module]:
        return [
            unit
            for unit in (self.embedding, *self.blocks.values(), self.output)
            if unit is not None
        ]

    def forward(self, x: Tensor) -> Tensor:
        if self.embedding is not None:
            if x.ndim != 2 or not 0 < x.size(1) <= self.cfg.context:
                raise ValueError("token batch must be [batch, 1..context]")
            if self.sequence and x.size(1) % self.group.size:
                raise ValueError("sequence length must be divisible by TP")
        units = self.units()
        for i, unit in enumerate(units):
            if self.executor is not None:
                following = units[i + 1] if i + 1 < len(units) else None
                x = self.executor(unit, x, following)
            elif (
                self.training
                and self.recompute
                and isinstance(unit, DecoderBlock)
                and (i - int(self.embedding is not None)) % self.recompute == 0
            ):
                x = checkpoint(unit, x, use_reentrant=False)
            else:
                x = unit(x)
        return x

    def tied_parameter(self) -> nn.Parameter | None:
        if self.cfg.tie_embeddings:
            if self.embedding is not None:
                return self.embedding.tokens.weight
            if self.output is not None:
                return self.output.head.weight
        return None


class Transformer(DecoderStage):
    """Complete decoder with loss, greedy/sampled generation and portable weight files."""

    def __init__(self, cfg: ModelConfig, **kwargs: Any):
        super().__init__(cfg, **kwargs)
        self.criterion = ParallelCrossEntropy(self.group)

    def loss(self, tokens: Tensor, labels: Tensor) -> Tensor:
        losses = self.criterion(self(tokens), labels)
        return losses.sum() / (labels != -100).sum().clamp_min(1)

    @torch.no_grad()
    def generate(
        self,
        tokens: Tensor,
        count: int,
        temperature: float = 0.0,
        top_k: int = 0,
        *,
        eos_id: int | None = None,
        vocab_limit: int | None = None,
    ) -> Tensor:
        if count < 0 or temperature < 0 or top_k < 0 or self.sequence:
            raise ValueError("generation needs nonnegative settings and sequence parallelism off")
        limit = self.cfg.vocab_size if vocab_limit is None else vocab_limit
        if not 0 < limit <= self.cfg.vocab_size or (eos_id is not None and not 0 <= eos_id < limit):
            raise ValueError("invalid generation vocabulary or EOS token")
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError("generation requires nonempty [batch, sequence] token ids")
        finished = torch.zeros_like(tokens[:, :1], dtype=torch.bool)
        was_training = self.training
        self.eval()
        try:
            for _ in range(count):
                logits = gather(self(tokens[:, -self.cfg.context :])[:, -1].float(), self.group)
                logits = logits[:, :limit]
                if temperature:
                    logits = logits / temperature
                    if top_k:
                        threshold = logits.topk(min(logits.size(-1), top_k)).values[:, -1:]
                        logits = logits.masked_fill(logits < threshold, -torch.inf)
                    nxt = torch.multinomial(logits.softmax(-1), 1)
                    self.group.broadcast(nxt)
                else:
                    nxt = logits.argmax(-1, keepdim=True)
                if eos_id is not None:
                    nxt.masked_fill_(finished, eos_id)
                    finished |= nxt == eos_id
                tokens = torch.cat((tokens, nxt), 1)
                if eos_id is not None and finished.all():
                    break
            return tokens
        finally:
            self.train(was_training)

    def save(self, path: str | Path) -> None:
        if self.group.size != 1 or self.executor is not None:
            raise ValueError("consolidate sharded training checkpoints before export")
        torch.save({"config": asdict(self.cfg), "weights": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path) -> Transformer:
        data = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(ModelConfig(**data["config"]))
        model.load_state_dict(data["weights"])
        return model
