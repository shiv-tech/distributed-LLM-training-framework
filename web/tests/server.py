"""Serve real, temporary CPU run records for browser tests. No fixture metrics are invented."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from titantrain.config import Config, ModelConfig, RunConfig, TrainConfig
from titantrain.monitor.files import atomic_json
from titantrain.monitor.report import write_report
from titantrain.monitor.server import create_app
from titantrain.monitor.trace import read_trace


def main():
    web = Path(__file__).resolve().parents[1]
    if len(sys.argv) == 2:
        import torch

        from titantrain.trainer import train

        torch.set_num_threads(1)
        root = Path(sys.argv[1])
        for name, layers, steps in [
            ("debug-baseline", 1, 5),
            ("decoder-swiglu", 2, 8),
            ("decoder-1m", 4, 32),
        ]:
            cfg = Config(
                model=ModelConfig(context=24, layers=layers),
                train=TrainConfig(
                    steps=steps,
                    device="cpu",
                    micro_batch=2,
                    evaluate_every=4,
                    warmup=2,
                    lr=0.002,
                    seed=14,
                ),
                run=RunConfig(
                    output=str(root / name),
                    checkpoint_every=8,
                    keep=2,
                    profile_steps=int(name == "decoder-swiglu"),
                ),
            )
            train(cfg)
            if cfg.run.profile_steps:
                snapshot = read_trace(root / name / "rank-0.trace.json")
                atomic_json(root / name / "rank-0.profile.json", snapshot)
        return
    with TemporaryDirectory(prefix="titantrain-ui-") as tmp:
        root = Path(os.getenv("TITANTRAIN_E2E_DATA", tmp))
        if root == Path(tmp):
            repo = web.parent
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=2",
                    "--module",
                    "titantrain",
                    "train",
                    "-c",
                    "configs/gloo.toml",
                    "--set",
                    f"run.output={root / 'gloo'}",
                ],
                cwd=repo,
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join([str(repo / "src"), os.getenv("PYTHONPATH", "")]),
                },
                check=True,
                timeout=180,
            )
            subprocess.run([sys.executable, __file__, tmp], check=True)
        write_report(
            root,
            ["decoder-1m", "decoder-swiglu", "gloo"],
            web / "dist",
            web / "playwright-report" / "recordings.html",
        )
        write_report(
            web.parent / "examples" / "recordings",
            ["text-cpu", "hybrid-cpu", "reference-cpu", "gpu-profile", "native-gpu", "gloo"],
            web / "dist",
            web / "playwright-report" / "measured.html",
        )
        uvicorn.run(
            create_app(root, ui=web / "dist"),
            host="127.0.0.1",
            port=int(os.getenv("TITANTRAIN_TEST_PORT", "18735")),
            log_level="warning",
        )


if __name__ == "__main__":
    main()
