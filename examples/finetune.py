"""Continue from the text demo with response-only training or a trainable low-rank adapter."""

import argparse
from dataclasses import replace
from pathlib import Path

from titantrain.config import Config, DataConfig, RunConfig
from titantrain.export import export
from titantrain.trainer import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["sft", "lora", "qlora", "continue", "full"])
    parser.add_argument("--base", type=Path, default=Path("runs/text/weights.pt"))
    args = parser.parse_args()
    cfg = Config.load("configs/text.toml")
    data = cfg.data
    if args.mode == "sft":
        data = DataConfig(
            path="examples/corpus/sft.jsonl", validation="examples/corpus/sft-valid.jsonl"
        )
    folder = Path("runs") / args.mode
    cfg = replace(
        cfg,
        data=data,
        train=replace(
            cfg.train, mode=args.mode, weights=str(args.base), steps=20, lr=0.001, warmup=2
        ),
        run=RunConfig(output=str(folder), checkpoint_every=10),
    )
    train(cfg)
    export(folder / "checkpoints", folder / "weights.pt")


if __name__ == "__main__":
    main()
