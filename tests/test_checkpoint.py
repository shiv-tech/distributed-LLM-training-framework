import json
import os
import random
import threading
from dataclasses import replace

import numpy as np
import pytest
import torch
from distributed_utils import launch

from titantrain.checkpoint import CheckpointError, Checkpoints, random_state, restore_random
from titantrain.cli import main
from titantrain.config import ParallelConfig
from titantrain.parallel.topology import Mesh


def test_read_only_verification(tmp_path, monkeypatch, capsys):
    with Checkpoints(tmp_path, Mesh(), keep=3) as store:
        assert not store.verify()["valid"]
        first = store.save(1, {"t": torch.arange(8)}, False)
        last = store.save(2, {"t": torch.arange(16)}, False)
    monkeypatch.setattr(torch, "load", lambda *_a, **_k: pytest.fail("decoded a checkpoint"))
    main(["verify", str(tmp_path)])
    latest = json.loads(capsys.readouterr().out)
    assert latest["valid"] and latest["newest_valid"] == last
    assert len(latest["generations"]) == 1
    shard = tmp_path / last / "rank-000000.pt"
    original = shard.read_bytes()
    shard.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(SystemExit) as failed:
        main(["verify", str(tmp_path), "--all"])
    assert failed.value.code == 1
    result = json.loads(capsys.readouterr().out)
    assert result["newest_valid"] == first
    assert result["generations"][0]["failures"][0]["rank"] == 0
    manifest = tmp_path / last / "manifest.json"
    data = json.loads(manifest.read_bytes())
    data["shards"][0]["sha256"] = "bad"
    manifest.write_text(json.dumps(data))
    with Checkpoints(tmp_path, Mesh()) as store:
        assert "invalid shard metadata" in store.verify()["generations"][0]["error"]


def test_async_isolation_retention_and_recovery(tmp_path):
    with Checkpoints(tmp_path, Mesh(), keep=2) as store:
        assert store.restore() is None
        t = torch.arange(3)
        old = store.save(1, {"t": t})
        t.zero_()
        store.finish()
        torch.testing.assert_close(store.restore()["t"], torch.arange(3))
        store.save(2, {"t": t}, False)
        latest = store.save(3, {"t": t + 2}, False)
        assert not (tmp_path / old).exists()
        (tmp_path / latest / "rank-000000.pt").write_bytes(b"truncated")
        torch.testing.assert_close(store.restore()["t"], t)
        store.save(4, {"t": t + 1}, False)
        assert len(list(tmp_path.glob("*/manifest.json"))) == 3  # one corrupt, two intact
        for path in tmp_path.glob("*/manifest.json"):
            path.write_bytes(b"broken")
        with pytest.raises(CheckpointError, match="no complete"):
            store.restore()


def test_write_failures(tmp_path, monkeypatch):
    with Checkpoints(tmp_path, Mesh()) as store:
        store.save(1, {"a": 1}, False)
        real = store._write
        attempts = []

        def flaky(tag, data):
            attempts.append(0)
            if len(attempts) == 1:
                raise OSError("transient")
            return real(tag, data)

        monkeypatch.setattr(store, "_write", flaky)
        store.save(2, {"a": 2}, False)
        assert len(attempts) == 2

        def fail(*args):
            raise OSError("no space")

        monkeypatch.setattr(store, "_write", fail)
        with pytest.raises(CheckpointError, match="not committed"):
            store.save(3, {"a": 3}, False)
        assert store.restore()["a"] == 2


def test_tied_snapshot_copies_exact_aliases_once(tmp_path):
    weight = torch.arange(9.0).view(3, 3)
    with Checkpoints(tmp_path, Mesh()) as store:
        store.save(1, {"head": weight, "embedding": weight.detach(), "other": weight.t()})
        weight.zero_()
        saved = store.restore()
    assert saved["head"].data_ptr() == saved["embedding"].data_ptr()
    assert saved["other"].data_ptr() != saved["head"].data_ptr()
    torch.testing.assert_close(saved["head"], torch.arange(9.0).view(3, 3))
    torch.testing.assert_close(saved["other"], saved["head"].t())


def test_cleanup_is_off_training_thread_and_drained(tmp_path, monkeypatch):
    running, release = threading.Event(), threading.Event()
    owner = threading.get_ident()
    with Checkpoints(tmp_path, Mesh(), keep=1) as store:
        store.save(1, {"step": 1}, False)
        prune = store._prune

        def blocked():
            if threading.get_ident() != owner:
                running.set()
            release.wait(5)
            prune()

        monkeypatch.setattr(store, "_prune", blocked)
        store.save(2, {"step": 2})
        store.finish()
        try:
            assert running.wait(5)
            assert len(list(tmp_path.glob("*/manifest.json"))) == 2
        finally:
            release.set()
        assert len(store.verify(all_generations=True)["generations"]) == 1


def test_rng(tmp_path):
    device = torch.device("cpu")
    with Checkpoints(tmp_path, Mesh()) as store:
        store.save(1, random_state(device))
        expected = random.random(), np.random.rand(), torch.rand(4)
        restore_random(store.restore(), device)
        torch.testing.assert_close((random.random(), np.random.rand(), torch.rand(4)), expected)


def _save_workers(mesh):
    directory = os.environ["TT_TEST_TMP"]
    with Checkpoints(directory, mesh) as store:
        with pytest.raises(CheckpointError, match="different checkpoint steps"):
            store.save(mesh.rank, {"invalid": True})
        state = {
            "model": {
                "a": torch.tensor([1.0, 2.0, 3.0])
                if not mesh.rank
                else torch.tensor([4.0, 5.0, 0.0])
            },
            "optimizer": {"states": {"a": {"v": torch.tensor([0, 1, 2]) + 3 * mesh.rank}}},
            "shapes": {"a": (5,)},
        }
        store.save(1, state)
        bad = store.save(2, {"bad": True})
        store.finish()
        if mesh.rank:
            (store.root / bad / "rank-000001.pt").write_bytes(b"partial")
        mesh.barrier()
        assert "model" in store.restore()


@pytest.mark.distributed
def test_coordinated_recovery_and_elastic_reshard(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_TEST_TMP", str(tmp_path / "snapshots"))
    cfg = ParallelConfig(dp=2, zero=3, elastic=True, timeout_s=45)
    launch(tmp_path, cfg, _save_workers)
    with Checkpoints(tmp_path / "snapshots", Mesh(replace(cfg, dp=1))) as store:
        state = store.restore()
        torch.testing.assert_close(state["model"]["a"], torch.arange(1.0, 6.0))
        torch.testing.assert_close(state["optimizer"]["states"]["a"]["v"], torch.arange(5))


@pytest.mark.integration
def test_s3_mirror(tmp_path, monkeypatch):
    moto = pytest.importorskip("moto")
    import boto3

    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with moto.mock_aws():
        boto3.client("s3").create_bucket(Bucket="titan-test")
        uri = "s3://titan-test/test"
        with Checkpoints(tmp_path / "a", Mesh(), s3=uri) as store:
            store.save(3, {"t": torch.arange(3)}, asynchronous=False)

            def fail(*_args):
                raise OSError("lost connection before commit")

            monkeypatch.setattr(store.mirror, "commit", fail)
            with pytest.raises(CheckpointError, match="publication failed"):
                store.save(4, {"t": torch.arange(4)}, asynchronous=False)
            assert len(list((tmp_path / "a").glob("*/manifest.json"))) == 1
            torch.testing.assert_close(store.restore()["t"], torch.arange(3))
        with Checkpoints(tmp_path / "b", Mesh(), s3=uri) as mirror:
            torch.testing.assert_close(mirror.restore()["t"], torch.arange(3))
            assert mirror.verify()["valid"]
            # A warm local cache must not disguise remote corruption in the audit.
            key = mirror.mirror.key(mirror.last_tag, "rank-000000.pt")
            boto3.client("s3").put_object(Bucket="titan-test", Key=key, Body=b"bad")
            assert not mirror.verify()["valid"]


@pytest.mark.integration
def test_s3_retention_keeps_last_good_copy(tmp_path, monkeypatch):
    moto = pytest.importorskip("moto")
    import boto3

    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with moto.mock_aws():
        client = boto3.client("s3")
        client.create_bucket(Bucket="titan-retention")
        uri = "s3://titan-retention/example"
        with Checkpoints(tmp_path / "a", Mesh(), keep=2, s3=uri) as store:
            first = store.save(1, {"i": 1}, False)
            second = store.save(2, {"i": 2}, False)
            key = store.mirror.key(second, "rank-000000.pt")
            original = client.get_object(Bucket="titan-retention", Key=key)["Body"].read()
            # Same length, different bytes. A warm local shard remains valid.
            body = bytes([original[0] ^ 1]) + original[1:]
            client.put_object(Bucket="titan-retention", Key=key, Body=body)
            store.save(3, {"i": 3}, False)
            assert first in store._tags()
        with Checkpoints(tmp_path / "b", Mesh(), keep=2, s3=uri) as cold:
            with pytest.raises(CheckpointError, match="--resume"):
                cold.require_fresh(tmp_path / "b")
            report = cold.verify(all_generations=True)
            assert [item["valid"] for item in report["generations"]] == [True, False, True]
            assert cold.restore()["i"] == 3
            cold.save(4, {"i": 4}, False)
            assert cold.verify(all_generations=True)["valid"]
            assert len(cold._tags()) == 2
