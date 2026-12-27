"""Typed, strict experiment configuration. This module is usable without importing torch."""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, get_type_hints


def one_of(name: str, value: str, options: str) -> None:
    if value not in options.split():
        raise ValueError(f"{name} must be one of {options}, got {value!r}")


def positive(**values: int | float) -> None:
    for name, value in values.items():
        if value <= 0 or not math.isfinite(value):
            raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 2048
    context: int = 128
    dim: int = 128
    layers: int = 4
    heads: int = 4
    kv_heads: int = 4
    hidden: int = 352
    position: str = "rope"
    rope_theta: float = 10000.0
    norm: str = "rms"
    eps: float = 1e-5
    activation: str = "swiglu"
    dropout: float = 0.0
    window: int = 0
    tie_embeddings: bool = True
    bias: bool = False

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    def __post_init__(self) -> None:
        positive(
            dim=self.dim,
            layers=self.layers,
            context=self.context,
            heads=self.heads,
            kv_heads=self.kv_heads,
            hidden=self.hidden,
            eps=self.eps,
            rope_theta=self.rope_theta,
        )
        if self.vocab_size < 2 or self.dim % self.heads or self.heads % self.kv_heads:
            raise ValueError("vocab_size >= 2, dim % heads == 0 and heads % kv_heads == 0 required")
        if self.position == "rope" and self.head_dim % 2:
            raise ValueError("RoPE needs an even head dimension")
        if not 0 <= self.dropout < 1 or not 0 <= self.window <= self.context:
            raise ValueError("dropout must be in [0,1) and window in [0,context]")
        one_of("position", self.position, "rope learned none")
        one_of("norm", self.norm, "layer rms")
        one_of("activation", self.activation, "gelu swiglu")

    def parameters(self) -> int:
        """Count unique trainable scalar parameters before adapter injection."""
        d = self.dim
        gate = 1 + int(self.activation == "swiglu")
        qkv = d + 2 * self.kv_heads * self.head_dim
        norms = d * (1 + int(self.norm == "layer"))
        attention = (d + int(self.bias)) * (qkv + d)
        mlp = (d + int(self.bias)) * gate * self.hidden + (self.hidden + int(self.bias)) * d
        positions = self.context * d if self.position == "learned" else 0
        return (
            (2 - self.tie_embeddings) * self.vocab_size * d
            + positions
            + norms
            + self.layers * (attention + mlp + 2 * norms)
        )


# vocabulary, context, width, depth, query heads, key/value heads, feed-forward width
PRESETS = {
    "1m": (2048, 128, 128, 4, 4, 4, 352),
    "10m": (4096, 512, 320, 7, 5, 5, 864),
    "50m": (16384, 1024, 576, 10, 12, 12, 1536),
    "125m": (32768, 2048, 768, 14, 12, 12, 2048),
    "350m": (32768, 2048, 1024, 25, 16, 16, 2752),
    "1b": (32768, 2048, 2048, 21, 16, 8, 5504),
    "3b": (32768, 4096, 3072, 28, 24, 8, 8192),
    "7b": (32768, 4096, 4096, 32, 32, 32, 11008),
}


def preset(name: str, **overrides: Any) -> ModelConfig:
    if name.lower() not in PRESETS:
        raise ValueError(f"Unknown model preset {name!r}. Choose from {list(PRESETS)}")
    return replace(ModelConfig(*PRESETS[name.lower()]), **overrides)


@dataclass(frozen=True)
class ParallelConfig:
    dp: int = 1
    tp: int = 1
    pp: int = 1
    sequence: bool = False
    placement: str = "dpt"
    schedule: str = "1f1b"
    chunks: int = 1
    sync: str = "async"
    bucket_mb: float = 16.0
    zero: int = 0
    optimizer_cpu: bool = False
    parameter_cpu: bool = False
    nvme_dir: str = ""
    prefetch: bool = True
    elastic: bool = False
    timeout_s: int = 180
    validate_collectives: bool = False

    @property
    def world_size(self) -> int:
        return self.dp * self.tp * self.pp

    @property
    def host_optimizer(self) -> bool:
        return self.optimizer_cpu or self.parameter_cpu or bool(self.nvme_dir)

    def shared_settings(self) -> dict[str, Any]:
        """All workers agree on the offload policy, even with different local mount paths."""
        return asdict(self) | {"nvme_dir": bool(self.nvme_dir)}

    def __post_init__(self) -> None:
        positive(
            dp=self.dp,
            tp=self.tp,
            pp=self.pp,
            chunks=self.chunks,
            bucket_mb=self.bucket_mb,
            timeout_s=self.timeout_s,
        )
        if sorted(self.placement) != list("dpt"):
            raise ValueError("placement must be a permutation of dpt (slowest axis first)")
        one_of("schedule", self.schedule, "gpipe 1f1b interleaved")
        one_of("sync", self.sync, "parameter flat bucket async")
        if (self.schedule == "interleaved") != (self.chunks > 1) or (
            self.chunks > 1 and self.pp < 2
        ):
            raise ValueError(
                "interleaved requires pp >= 2 and chunks >= 2, other schedules need chunks = 1"
            )
        if self.zero not in range(4):
            raise ValueError("zero must be 0, 1, 2 or 3")
        if self.parameter_cpu and self.zero != 3:
            raise ValueError("parameter_cpu requires ZeRO stage 3")
        if self.sequence and self.tp == 1:
            raise ValueError("sequence parallelism requires tp > 1")

    def for_world(self, world: int) -> ParallelConfig:
        if self.elastic and world > 0 and world % (self.tp * self.pp) == 0:
            return replace(self, dp=world // (self.tp * self.pp))
        if world != self.world_size:
            raise ValueError(f"WORLD_SIZE={world}, expected dp * tp * pp = {self.world_size}")
        return self


@dataclass(frozen=True)
class DataConfig:
    path: str = ""
    validation: str = ""
    tokenizer: str = "byte"
    text_key: str = "text"
    workers: int = 0
    prefetch: int = 2
    synthetic_samples: int = 4096
    shuffle: bool = True
    pad_id: int = 0
    streaming: bool = False
    deduplicate: bool = False
    fingerprint: str = "sampled"

    def __post_init__(self) -> None:
        positive(prefetch=self.prefetch, synthetic_samples=self.synthetic_samples)
        one_of("fingerprint", self.fingerprint, "sampled full none")
        if self.workers < 0 or self.pad_id < 0:
            raise ValueError("workers and pad_id must be non-negative")


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 10
    micro_batch: int = 2
    accumulation: int = 1
    global_batch: int = 0
    seed: int = 42
    lr: float = 3e-4
    min_lr: float = 0.0
    weight_decay: float = 0.1
    clip: float = 1.0
    warmup: int = 0
    decay: str = "cosine"
    optimizer: str = "adamw"
    precision: str = "fp32"
    loss_scale: float = 0.0
    dynamic_scale: bool = True
    deterministic: bool = False
    device: str = "auto"
    kernel: str = "torch"
    recompute: int = 0
    offload_activations: bool = False
    evaluate_every: int = 0
    eval_batches: int = 2
    patience: int = 0
    mode: str = "pretrain"
    weights: str = ""
    lora_rank: int = 8
    lora_alpha: float = 16.0
    cuda_graph: bool = False

    def __post_init__(self) -> None:
        positive(
            steps=self.steps,
            micro_batch=self.micro_batch,
            accumulation=self.accumulation,
            lr=self.lr,
            eval_batches=self.eval_batches,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
        )
        for key in (
            "min_lr",
            "weight_decay",
            "clip",
            "warmup",
            "recompute",
            "evaluate_every",
            "patience",
            "loss_scale",
            "global_batch",
            "seed",
        ):
            value = getattr(self, key)
            if value < 0 or not math.isfinite(value):
                raise ValueError(f"{key} must be finite and non-negative")
        if self.min_lr > self.lr or self.warmup > self.steps:
            raise ValueError("min_lr must not exceed lr, and warmup must not exceed steps")
        if self.patience and not self.evaluate_every:
            raise ValueError("early stopping requires evaluate_every")
        one_of("precision", self.precision, "fp32 fp16 bf16 fp8")
        one_of("optimizer", self.optimizer, "sgd adam adamw")
        one_of("decay", self.decay, "constant linear cosine")
        one_of("device", self.device, "auto cuda cpu")
        one_of("kernel", self.kernel, "torch triton native")
        if self.cuda_graph:
            if self.device == "cpu":
                raise ValueError("training graphs require CUDA")
            if self.recompute or self.offload_activations:
                raise ValueError(
                    "training graphs require resident activations without recomputation"
                )
            if self.precision == "fp8" or self.mode == "qlora":
                raise ValueError("training graphs do not support FP8 or quantized adapters")
        if self.kernel == "native" and self.precision != "fp32":
            raise ValueError("native CUDA training requires fp32")
        one_of("mode", self.mode, "pretrain continue full sft lora qlora")
        if self.precision == "fp8" and self.mode == "qlora":
            raise ValueError("QLoRA replaces the projections used by FP8. Use bf16, fp16 or fp32")
        if self.mode != "pretrain" and not self.weights:
            raise ValueError("supply train.weights to initialize a continued or fine-tuning run")


@dataclass(frozen=True)
class RunConfig:
    output: str = "runs/debug"
    checkpoint_every: int = 0
    keep: int = 3
    resume: bool = False
    oom_backoff: bool = False
    asynchronous: bool = True
    s3: str = ""
    profile_steps: int = 0
    tensorboard: bool = False
    mlflow: bool = False
    prometheus_port: int = 0
    prometheus_host: str = "127.0.0.1"
    otlp: str = ""
    blas_workspace_kib: int = -1

    def __post_init__(self) -> None:
        positive(keep=self.keep)
        if self.blas_workspace_kib < -1:
            raise ValueError("blas_workspace_kib must be -1 (automatic) or nonnegative")
        if (
            self.checkpoint_every < 0
            or self.profile_steps < 0
            or not 0 <= self.prometheus_port <= 65535
        ):
            raise ValueError("invalid checkpoint interval, profile length or Prometheus port")
        if not self.output or (self.s3 and not self.s3.startswith("s3://")):
            raise ValueError(
                "set a run output directory and use s3://bucket/prefix for object storage"
            )
        if not self.prometheus_host:
            raise ValueError("set a Prometheus listen address")


@dataclass(frozen=True)
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    run: RunConfig = field(default_factory=RunConfig)

    @property
    def batch_size(self) -> int:
        return (
            self.train.global_batch
            or self.train.micro_batch * self.train.accumulation * self.parallel.dp
        )

    def __post_init__(self) -> None:
        m, p, t = self.model, self.parallel, self.train
        if any(size % p.tp for size in (m.heads, m.hidden, m.vocab_size)):
            raise ValueError("heads, hidden and vocab_size must be divisible by tp")
        if m.kv_heads % p.tp and p.tp % m.kv_heads:
            raise ValueError("kv_heads must divide tp or be divisible by it")
        if p.sequence and m.context % p.tp:
            raise ValueError("sequence parallelism needs context divisible by tp")
        if p.chunks * p.pp > m.layers:
            raise ValueError("at least one layer per pipeline chunk required")
        if self.data.pad_id >= m.vocab_size:
            raise ValueError("pad_id outside vocabulary")
        if t.mode == "sft" and not self.data.path:
            raise ValueError("SFT requires prompt/response data")
        if t.mode == "sft" and any(
            path.endswith(".bin") for path in (self.data.path, self.data.validation)
        ):
            raise ValueError("SFT requires prompt and response fields, not a flat token file")
        if self.data.streaming and (not self.data.path or self.data.workers or self.data.shuffle):
            raise ValueError("streaming requires a path, shuffle=false and workers=0")
        if p.elastic and not t.global_batch:
            raise ValueError("set global_batch to preserve effective batch under elastic DP")
        if t.cuda_graph and (p.world_size != 1 or p.zero or p.elastic):
            raise ValueError("training graphs require one fixed worker and ZeRO stage 0")
        if t.cuda_graph and p.schedule != "1f1b":
            raise ValueError("training graphs require a 1f1b microbatch schedule")
        if t.kernel == "triton" and t.device == "cpu":
            raise ValueError("Triton training requires a supported CUDA GPU")
        if t.kernel == "native" and t.device == "cpu":
            raise ValueError("native training requires a CUDA GPU")
        if t.kernel == "triton" and (m.head_dim > 128 or m.dim > 65536):
            raise ValueError("Triton training requires head width <= 128 and model width <= 65536")
        if p.zero and t.optimizer != "adamw":
            raise ValueError("sharded optimization supports AdamW")
        if p.nvme_dir and t.optimizer == "sgd":
            raise ValueError("plain SGD has no moments to offload")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        groups = get_type_hints(cls)
        if unknown := set(raw) - groups.keys():
            raise ValueError(f"Unknown sections {sorted(unknown)}")
        result: dict[str, Any] = {}
        for name, group in groups.items():
            if not isinstance(raw.get(name, {}), dict):
                raise ValueError(f"Expected a table for {name}")
            values = dict(raw.get(name, {}))
            if name == "model" and "preset" in values:
                values = asdict(preset(values.pop("preset"))) | values
            if unknown := set(values) - {f.name for f in fields(group)}:
                raise ValueError(f"Unknown keys in {name}: {sorted(unknown)}")
            types = get_type_hints(group)
            for k, v in values.items():
                if types[k] is float and type(v) is int:
                    values[k] = float(v)
                elif type(v) is not types[k]:
                    raise ValueError(f"{name}.{k} requires {types[k].__name__}")
            result[name] = group(**values)
        return cls(**result)

    @classmethod
    def load(cls, path: str | Path | None = None, overrides: tuple[str, ...] = ()) -> Config:
        doc: dict[str, Any] = {}
        if path:
            path = Path(path)
            data = path.read_text(encoding="utf-8")
            doc = json.loads(data) if path.suffix == ".json" else tomllib.loads(data)
        for override in overrides:
            key, separator, value = override.partition("=")
            if not separator or key.count(".") != 1:
                raise ValueError(f"Override must have form section.key=value: {override}")
            section, field_name = key.split(".")
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                parsed = value
            doc.setdefault(section, {})[field_name] = parsed
        return cls.from_dict(doc)
