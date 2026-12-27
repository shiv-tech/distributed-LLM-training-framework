"""Two independent torchrun agents on loopback, each owning one local Gloo worker."""

import hashlib
import json
import os
import signal
import socket
import subprocess
import time
import uuid

import pytest


@pytest.mark.integration
@pytest.mark.skipif(
    os.name != "posix" or os.getenv("TITANTRAIN_TEST_AGENTS") != "1",
    reason="opt-in POSIX two-agent rendezvous",
)
def test_two_agents_one_shared_generation(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {
        **os.environ,
        "NNODES": "2",
        "NPROC_PER_NODE": "1",
        "MAX_RESTARTS": "0",
        "GLOO_SOCKET_IFNAME": "lo",
        "RDZV_ENDPOINT": f"127.0.0.1:{port}",
        "RDZV_ID": uuid.uuid4().hex,
    }
    out = tmp_path / "shared"
    command = [
        "bash",
        "scripts/launch.sh",
        "configs/gloo.toml",
        "--set",
        "train.steps=2",
        "--set",
        f"run.output={out}",
    ]
    agents = []
    try:
        for _ in range(2):
            agents.append(subprocess.Popen(command, env=env, start_new_session=True))
        deadline = time.monotonic() + 600
        while any(p.poll() is None for p in agents):
            assert time.monotonic() < deadline, "two-agent launch timed out"
            assert all(p.returncode in (0, None) for p in agents)
            time.sleep(0.25)
        assert all(p.returncode == 0 for p in agents)
    finally:
        for proc in agents:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=15)
    for rank in range(2):
        data = json.loads((out / f"environment-{rank}.json").read_text())
        assert (data["rank"], data["local_rank"], data["restart_count"]) == (rank, 0, 0)
    status = json.loads((out / "status.json").read_text())
    assert status["state"] == "completed"
    assert status["tokens"] == 2 * 7 * 32
    directory = out / "checkpoints" / status["checkpoint"]
    manifest = json.loads((directory / "manifest.json").read_text())
    assert len(manifest["shards"]) == 2
    for rank, shard in enumerate(manifest["shards"]):
        with (directory / f"rank-{rank:06}.pt").open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == shard["sha256"]
