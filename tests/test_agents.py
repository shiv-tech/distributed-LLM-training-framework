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


def _agent_env():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return {
        **os.environ,
        "NNODES": "2",
        "NPROC_PER_NODE": "1",
        "MAX_RESTARTS": "0",
        "GLOO_SOCKET_IFNAME": "lo",
        "RDZV_ENDPOINT": f"127.0.0.1:{port}",
        "RDZV_ID": uuid.uuid4().hex,
    }


def _run_agents(env, command, wait_for=None):
    agents = []
    try:
        deadline = time.monotonic() + 750
        for index in range(2):
            if index and wait_for is not None:
                while not wait_for.is_file():
                    assert time.monotonic() < deadline, "first group did not commit"
                    assert agents[0].poll() is None, "first agent exited before the second joined"
                    time.sleep(0.25)
            agents.append(subprocess.Popen(command, env=env, start_new_session=True))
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


@pytest.mark.integration
@pytest.mark.skipif(
    os.name != "posix" or os.getenv("TITANTRAIN_TEST_AGENTS") != "1",
    reason="opt-in POSIX two-agent rendezvous",
)
def test_two_agents_one_shared_generation(tmp_path):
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
    _run_agents(_agent_env(), command)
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


@pytest.mark.integration
@pytest.mark.skipif(
    os.name != "posix" or os.getenv("TITANTRAIN_TEST_RESIZE") != "1",
    reason="opt-in live torchrun elastic membership change",
)
def test_join_live_training(tmp_path):
    """Start with a single agent, then add a second one while step two is in progress."""
    import torch

    from titantrain.checkpoint import Checkpoints
    from titantrain.config import Config
    from titantrain.data.loader import BatchSource
    from titantrain.parallel.topology import Mesh
    from titantrain.trainer import Trainer

    env = _agent_env()
    env.update(NNODES="1:2", MAX_RESTARTS="1", RDZV_CONF="last_call_timeout=3,join_timeout=350")
    env.pop("TORCH_DISABLE_SHARE_RDZV_TCP_STORE", None)
    env["PYTHONPATH"] = os.pathsep.join([os.path.abspath("src"), env.get("PYTHONPATH", "")])
    out = tmp_path / "elastic"
    command = [
        "bash",
        "scripts/torchrun.sh",
        "--monitor-interval=0.5",
        "tests/fixtures/resize_worker.py",
        str(out),
    ]
    _run_agents(env, command, wait_for=out / "ready-for-peer")
    for rank in range(2):
        joined = json.loads((out / f"joined-{rank}.json").read_text())
        assert joined == {"step": 3, "cursor": 19}
    final = Config.load(out / "config.json")
    assert final.parallel.dp == 2
    status = json.loads((out / "status.json").read_text())
    assert (status["state"], status["updates"]) == ("completed", 4)
    one = Config.load(out / "config.json", ("parallel.dp=1",))
    mesh = Mesh(one.parallel)
    with Checkpoints(out / "checkpoints", mesh) as store:
        assert store.verify(all_generations=True)["valid"]
        state = store.restore()
    reference = Trainer(one, mesh)
    try:
        source = BatchSource(one, mesh)
        for _ in range(4):
            reference.step(source.next())
        torch.testing.assert_close(
            state["model"], reference.stages.state_dict(), atol=2e-5, rtol=2e-4
        )
        assert state["progress"]["cursor"] == reference.progress.cursor == 26
    finally:
        reference.close()
