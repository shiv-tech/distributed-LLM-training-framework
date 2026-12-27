"""Constrain the worker's own allocator, then require a real torchrun recovery."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest


def capped_worker(output: str) -> None:
    import torch

    from titantrain.config import Config, RunConfig, TrainConfig, preset
    from titantrain.trainer import train

    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info(0)
    if free < 1024**3:
        raise RuntimeError("This test needs 1 GiB of free device memory for the CUDA context")
    # The logits alone use 96 MiB at microbatch 16. Limit only this process's
    # caching allocator, including after restart. Never fill the physical device.
    torch.cuda.set_per_process_memory_fraction(256 * 1024**2 / total, 0)
    train(
        Config(
            model=preset("1m", vocab_size=12288),
            train=TrainConfig(
                device="cuda", steps=2, global_batch=16, micro_batch=16, decay="constant"
            ),
            run=RunConfig(output, checkpoint_every=1, asynchronous=False, oom_backoff=True),
        )
    )


@pytest.mark.cuda
@pytest.mark.integration
@pytest.mark.skipif(
    sys.platform != "linux" or os.getenv("TITANTRAIN_TEST_CUDA_OOM") != "1",
    reason="opt-in Linux CUDA allocator limit and torchrun restart",
)
def test_allocator_oom_restart(tmp_path):
    import torch

    from titantrain.checkpoint import Checkpoints
    from titantrain.config import Config
    from titantrain.parallel.topology import Mesh

    if not torch.cuda.is_available():
        pytest.skip("needs a visible CUDA device")
    output = tmp_path / "capped"
    env = {
        **os.environ,
        "NNODES": "1",
        "NPROC_PER_NODE": "1",
        "MAX_RESTARTS": "4",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": os.pathsep.join([os.path.abspath("src"), os.getenv("PYTHONPATH", "")]),
    }
    proc = subprocess.Popen(
        ["bash", "scripts/torchrun.sh", str(Path(__file__).resolve()), str(output)],
        env=env,
        start_new_session=True,
    )
    try:
        assert proc.wait(timeout=900) == 0
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=15)
    cfg = Config.load(output / "config.json")
    assert 1 <= cfg.train.micro_batch < 16
    assert cfg.batch_size == 16
    assert list(output.glob("oom-*.txt")) and list(output.glob("oom-*.pickle"))
    hints = [json.loads(path.read_text()) for path in output.glob(".backoff/*/oom-*.json")]
    assert min(hint["micro_batch"] for hint in hints) == cfg.train.micro_batch
    assert all(hint["global_batch"] == 16 for hint in hints)
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2]
    assert all(r["valid_tokens"] == 2048 and not r["skipped"] for r in rows)
    assert rows[0]["restart_count"] >= 1
    status = json.loads((output / "status.json").read_text())
    assert (status["state"], status["updates"], status["tokens"]) == ("completed", 2, 4096)
    with Checkpoints(output / "checkpoints", Mesh()) as store:
        report = store.verify(all_generations=True)
    assert report["valid"] and len(report["generations"]) == 2


if __name__ == "__main__":
    capped_worker(sys.argv[1])
