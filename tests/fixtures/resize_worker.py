"""Join an elastic rendezvous, pause at a real durable step and continue on two workers."""

import json
import os
import signal
import sys
import threading
import time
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
    if os.getenv("TITANTRAIN_TEST_RESIZE") != "1" or "TORCHELASTIC_RUN_ID" not in os.environ:
        raise RuntimeError("run this membership fixture through test_agents.py")
    output = Path(sys.argv[1])
    world = int(os.environ["WORLD_SIZE"])
    departure = os.environ["TT_TEST_DEPART"]
    second = os.getenv("TT_TEST_SECOND_AGENT") == "1"
    cfg = Config(
        model=ModelConfig(33, 6, 12, 2, 3, 1, 25),
        data=DataConfig(synthetic_samples=19),
        parallel=ParallelConfig(elastic=True, zero=3, timeout_s=120),
        train=TrainConfig(steps=4, global_batch=7, micro_batch=2, device="cpu", decay="constant"),
        run=RunConfig(str(output), resume=True, checkpoint_every=1, asynchronous=False, keep=5),
    )

    def boundary(row):
        if world == 1 and row["step"] == 2:
            # Delay the second step's stop vote until torchrun replaces this group.
            # Delegate the real termination signal to the trainer's own graceful handler.
            notified = threading.Event()
            original = signal.getsignal(signal.SIGTERM)

            def handle(signum, frame):
                original(signum, frame)
                notified.set()

            signal.signal(signal.SIGTERM, handle)
            try:
                (output / "ready-for-peer").touch()
                if not notified.wait(300):
                    raise TimeoutError("the local peer did not join the rendezvous")
            finally:
                signal.signal(signal.SIGTERM, original)
        elif world == 2:
            path = output / ("joined-" + os.environ["RANK"] + ".json")
            if not path.exists():
                path.write_text(json.dumps({"step": row["step"], "cursor": row["cursor"]}))
            if second and row["step"] == 3 and departure == "stop":
                # Exercise the trainer's real signal handler and collective stop vote.
                signal.raise_signal(signal.SIGTERM)
            if second and row["step"] == 4 and departure == "loss":
                # torchrun gives its worker a separate session. Exit without a
                # checkpoint as soon as the test removes this worker's own agent.
                parent = os.getppid()
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                (output / "peer-can-leave").touch()
                deadline = time.monotonic() + 180
                while time.monotonic() < deadline:
                    if os.getppid() != parent:
                        os._exit(23)
                    time.sleep(0.05)
                raise TimeoutError("the test supervisor did not remove the second agent")

    state = train(cfg, callbacks=(boundary,))
    if world == 2:
        expected = (3, 19) if departure == "stop" else (4, 26)
        assert (state.step, state.cursor) == expected


if __name__ == "__main__":
    main()
