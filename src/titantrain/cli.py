"""Command-line front end. Infrastructure clients are imported on demand."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

from . import __version__
from .config import PRESETS, Config, ParallelConfig, preset


def _experiment(parser):
    parser.add_argument("-c", "--config", type=Path, help="TOML or JSON experiment")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override one config field, repeatable",
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="titantrain", description="Train partitioned decoder Transformers"
    )
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="report visible devices, topology and profiling tools")
    commands.add_parser("presets", help="list exact decoder parameter counts")
    p = commands.add_parser("train", help="start a worker, use torchrun for multiple ranks")
    _experiment(p)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--auto-microbatch-gib",
        type=float,
        metavar="GIB",
        help="estimate a microbatch for this per-device budget, preserving global batch",
    )
    p = commands.add_parser(
        "plan", help="estimate memory and print rank groups without allocating a model"
    )
    _experiment(p)
    p.add_argument("--vram-gib", type=float, help="rank memory budget for recommendations")
    p.add_argument("--world", type=int, help="candidate world size")
    p.add_argument("--local-gpus", type=int, help="GPUs per candidate host")
    p = commands.add_parser("simulate", help="print a simulated pipeline timeline")
    p.add_argument("--pp", type=int, default=4)
    p.add_argument("--microbatches", type=int, default=8)
    p.add_argument("--schedule", choices=("gpipe", "1f1b", "interleaved"), default="1f1b")
    p.add_argument("--chunks", type=int, default=1)
    for command in ("tokenize", "bpe"):
        p = commands.add_parser(
            command,
            help="pack a document corpus" if command == "tokenize" else "learn byte-pair merges",
        )
        p.add_argument("input")
        p.add_argument("output", type=Path)
        p.add_argument("--key", default="text")
        p.add_argument("--deduplicate", action="store_true")
        if command == "tokenize":
            p.add_argument("--tokenizer", default="byte")
        else:
            p.add_argument("--size", type=int, default=512)
    p = commands.add_parser(
        "verify", help="check checkpoint sizes and SHA-256 without loading tensors"
    )
    p.add_argument("directory", type=Path)
    p.add_argument("--s3", default="")
    p.add_argument("--all", action="store_true", help="check older retained generations too")
    p = commands.add_parser(
        "compare", help="check distributed weights and moments against one dense checkpoint"
    )
    p.add_argument("reference", type=Path, help="single-worker stage-0 checkpoint directory")
    p.add_argument("candidate", type=Path, help="candidate checkpoint directory")
    p.add_argument("--atol", type=float, default=2e-5)
    p.add_argument("--rtol", type=float, default=2e-4)
    p.add_argument("--out", type=Path)
    p = commands.add_parser("export", help="consolidate the latest intact checkpoint on CPU")
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--s3", default="")
    p = commands.add_parser("generate", help="sample a portable weight file")
    p.add_argument("weights", type=Path)
    p.add_argument("prompt")
    p.add_argument("--tokenizer", default="byte")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p = commands.add_parser("bench", help="run measured comparison benchmarks")
    _experiment(p)
    p.add_argument("suite", choices=("kernels", "comm", "precision", "training"))
    p.add_argument(
        "--backend", choices=("torch", "native", "triton", "cublaslt", "cutlass"), default="torch"
    )
    p.add_argument("--ops", default="", help="comma-separated kernel names")
    p.add_argument("--rows", type=int, default=37)
    p.add_argument("--width", type=int, default=58)
    p.add_argument("--backward", action="store_true")
    p.add_argument("--graph", action="store_true", help="also time static CUDA Graph replay")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--elements", type=int, default=262144)
    p.add_argument("--host-size", type=int)
    p.add_argument("--out", type=Path)
    p = commands.add_parser("trace", help="summarize PyTorch CPU/CUDA activity and NCCL overlap")
    p.add_argument("path", type=Path, help="one rank's Chrome trace (.json or .json.gz)")
    p.add_argument("--top", type=int, default=0, help="include names of the N longest operators")
    p.add_argument("--out", type=Path)
    p = commands.add_parser("report", help="bundle recorded metrics as a standalone HTML report")
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument(
        "--run", action="append", required=True, help="run name, repeat for multiple runs"
    )
    p.add_argument("--limit", type=int, default=5000, help="last steps per rank, at most 20000")
    p.add_argument("--ui", type=Path, default=Path("web/dist"), help="trusted console build")
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("serve", help="run the optional observability and local job API")
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8123)
    p.add_argument("--ui", type=Path)
    return root


def _print(report, output: Path | None = None):
    raw = json.dumps(report, indent=2, allow_nan=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(raw + "\n", encoding="utf-8")
    print(raw)


def _bench(cfg, args):
    from . import benchmark
    from .kernels.reference import OPS
    from .optim.precision import precision_dtype
    from .parallel.topology import Mesh, select_device

    if args.graph and args.suite != "kernels":
        raise ValueError("--graph is only available for kernel benchmarks")
    if args.suite == "comm":
        with Mesh.start(
            ParallelConfig(dp=int(os.getenv("WORLD_SIZE", "1"))), cfg.train.device
        ) as mesh:
            report = benchmark.communication(
                mesh, args.elements, args.warmup, args.repeats, args.host_size
            )
            if mesh.rank == 0:
                _print(report, args.out)
    elif args.suite == "training":
        from .throughput import training

        with Mesh.start(cfg.parallel, cfg.train.device) as mesh:
            report = training(cfg, mesh, args.warmup, args.repeats)
            if mesh.rank == 0:
                _print(report, args.out)
    elif args.suite == "precision":
        with Mesh.start(cfg.parallel, cfg.train.device) as mesh:
            _print(benchmark.precision(cfg, mesh, args.repeats), args.out)
    else:
        device = select_device(cfg.train.device)
        if cfg.train.precision == "fp8":
            raise ValueError("FP8 applies to training projections. Use bench precision")
        dtype = precision_dtype(cfg.train.precision, device)
        names = list(OPS)
        if args.backend == "native":
            from .kernels.native import SUPPORTED

            names = sorted(SUPPORTED)
        elif args.backend in ("cublaslt", "cutlass"):
            names = ["matmul"]
        if args.ops:
            names = args.ops.split(",")
        _print(
            benchmark.kernels(
                device,
                args.backend,
                dtype,
                names,
                args.rows,
                args.width,
                args.warmup,
                args.repeats,
                args.backward,
                args.graph,
            ),
            args.out,
        )


def execute(args: argparse.Namespace) -> None:
    cmd = args.command
    if cmd == "presets":
        _print(
            {
                key: {"parameters": preset(key).parameters(), **asdict(preset(key))}
                for key in PRESETS
            }
        )
    elif cmd == "doctor":
        from .runtime import hardware

        _print(hardware().to_dict())
    elif cmd in {"plan", "train", "bench"}:
        from .parallel.topology import coordinates, lines
        from .planning import estimate, max_microbatch, recommend

        cfg = Config.load(args.config, tuple(args.set))
        if cmd == "plan":
            p = cfg.parallel
            data = {
                "kind": "estimate",
                "parameters": cfg.model.parameters(),
                "global_batch": cfg.batch_size,
                "world_size": p.world_size,
                "memory": estimate(cfg).report(),
                "ranks": [asdict(c) for c in coordinates(p)],
                "groups": {a + "p": lines(p, a) for a in "dtp"},
            }
            if args.vram_gib is not None:
                size = int(args.vram_gib * 1024**3)
                world = args.world or p.world_size
                data["max_microbatch"] = max_microbatch(cfg, size)
                data["recommendations"] = recommend(cfg, world, size, args.local_gpus or world)
            _print(data)
        elif cmd == "train":
            from .trainer import train

            if args.resume:
                cfg = replace(cfg, run=replace(cfg.run, resume=True))
            if args.auto_microbatch_gib is not None:
                cfg = replace(
                    cfg, parallel=cfg.parallel.for_world(int(os.environ.get("WORLD_SIZE", "1")))
                )
                mb = max_microbatch(cfg, int(args.auto_microbatch_gib * 1024**3))
                if not mb:
                    raise ValueError("no microbatch fits the specified budget with 20% headroom")
                cfg = replace(
                    cfg, train=replace(cfg.train, micro_batch=mb, global_batch=cfg.batch_size)
                )
            train(cfg)
        else:
            from .trainer import execution_policy

            with execution_policy(cfg):
                _bench(cfg, args)
    elif cmd == "simulate":
        from .parallel.schedule import plan

        print(plan(args.pp, args.microbatches, args.schedule, args.chunks).render())
    elif cmd in {"bpe", "tokenize"}:
        from .data.corpus import texts, tokenize_file
        from .data.tokenizer import BytePair, load_tokenizer

        source = texts(args.input, args.key, args.deduplicate)
        if cmd == "bpe":
            tok = BytePair.train(source, args.size)
            tok.save(args.output)
            print(f"vocab_size={tok.vocab_size}")
        else:
            count = tokenize_file(source, load_tokenizer(args.tokenizer), args.output)
            print(f"tokens={count}")
    elif cmd == "generate":
        import torch

        from .data.tokenizer import load_tokenizer
        from .model import Transformer

        torch.manual_seed(args.seed)
        model = Transformer.load(args.weights)
        tokenizer = load_tokenizer(args.tokenizer)
        ids = tokenizer.encode(args.prompt)
        if not ids or max(ids) >= model.cfg.vocab_size:
            raise ValueError("provide a nonempty prompt and compatible tokenizer")
        tokens = model.generate(
            torch.tensor([ids]),
            args.tokens,
            args.temperature,
            args.top_k,
            eos_id=tokenizer.eos_id,
            vocab_limit=min(tokenizer.vocab_size, model.cfg.vocab_size),
        )
        print(tokenizer.decode(tokens[0].tolist()))
    elif cmd == "verify":
        from .checkpoint import Checkpoints
        from .parallel.topology import Mesh

        with Checkpoints(args.directory, Mesh(), s3=args.s3) as store:
            result = store.verify(all_generations=args.all)
        _print(result)
        if not result["valid"]:
            raise SystemExit(1)
    elif cmd == "compare":
        from .parity import compare_checkpoints

        if args.out and (
            args.out.suffix.lower() != ".json"
            or any(
                args.out.resolve().is_relative_to(root.resolve())
                for root in (args.reference, args.candidate)
            )
        ):
            raise ValueError("choose a .json report outside the checkpoint directories")
        result = compare_checkpoints(args.reference, args.candidate, atol=args.atol, rtol=args.rtol)
        _print(result, args.out)
        if not result["matched"]:
            raise SystemExit(1)
    elif cmd == "export":
        from .export import export

        print(export(args.directory, args.output, s3=args.s3))
    elif cmd == "trace":
        from .monitor.trace import read_trace

        if args.out and args.out.resolve() == args.path.resolve():
            raise ValueError("keep the source trace intact")
        _print(read_trace(args.path, top=args.top), args.out)
    elif cmd == "report":
        from .monitor.report import write_report

        write_report(args.root, args.run, args.ui, args.out, limit=args.limit)
        print(args.out)
    elif cmd == "serve":
        import uvicorn

        from .monitor.server import create_app

        uvicorn.run(create_app(args.root, ui=args.ui), host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    args = parser().parse_args(argv)
    try:
        execute(args)
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print(f"titantrain: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
