"""An isolated test worker that exits abruptly after the second committed generation."""

import os
import sys
from pathlib import Path

from titantrain.config import (
    Config,
    DataConfig,
    ModelConfig,
    ParallelConfig,
    RunConfig,
    TrainConfig,
)
from titantrain.trainer import train


def main():
    if os.getenv("TITANTRAIN_TEST_RESTART") != "1" or "TORCHELASTIC_RUN_ID" not in os.environ:
        raise RuntimeError("run this fault-injection fixture through test_elastic.py")
    output = Path(sys.argv[1])
    cfg = Config(
        model=ModelConfig(33, 6, 12, 2, 3, 1, 25, bias=False),
        data=DataConfig(synthetic_samples=19),
        parallel=ParallelConfig(dp=2, zero=3, elastic=True, timeout_s=90),
        train=TrainConfig(steps=4, global_batch=7, micro_batch=2, device="cpu", decay="constant"),
        run=RunConfig(str(output), resume=True, checkpoint_every=2, asynchronous=False),
    )

    def inject(row):
        if (
            row["step"] == 3
            and os.environ["RANK"] == "1"
            and os.environ["TORCHELASTIC_RESTART_COUNT"] == "0"
        ):
            (output / "exit-injected").touch()
            os._exit(23)

    progress = train(cfg, callbacks=(inject,))
    assert progress.step == 4


if __name__ == "__main__":
    main()
