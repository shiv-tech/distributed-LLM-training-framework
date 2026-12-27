"""Opt-in S3 wire-protocol test. Every request goes to a temporary loopback server."""

import os
import secrets
import socket
import subprocess
import time

import pytest
import torch

from titantrain.checkpoint import Checkpoints
from titantrain.parallel.topology import Mesh

SERVER = os.environ.get("TITANTRAIN_TEST_RCLONE")


@pytest.mark.integration
@pytest.mark.services
@pytest.mark.skipif(not SERVER, reason="set TITANTRAIN_TEST_RCLONE to a local rclone executable")
def test_s3_wire_roundtrip(tmp_path, monkeypatch):
    boto3 = pytest.importorskip("boto3")
    for key in list(os.environ):
        if key.startswith(("AWS_", "RCLONE_")):
            monkeypatch.delenv(key)
    monkeypatch.setattr(boto3, "DEFAULT_SESSION", None)
    access, secret = secrets.token_hex(10), secrets.token_hex(20)
    directory = tmp_path / "objects"
    directory.mkdir()
    config = tmp_path / "rclone.conf"
    config.write_text("")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = sock.getsockname()
    host = f"{address[0]}:{address[1]}"
    endpoint = f"http://{host}"
    for key, value in {
        "AWS_ACCESS_KEY_ID": access,
        "AWS_SECRET_ACCESS_KEY": secret,
        "AWS_DEFAULT_REGION": "us-east-1",
        "AWS_ENDPOINT_URL_S3": endpoint,
        "AWS_EC2_METADATA_DISABLED": "true",
        "AWS_SHARED_CREDENTIALS_FILE": os.devnull,
        "AWS_CONFIG_FILE": os.devnull,
        "AWS_REQUEST_CHECKSUM_CALCULATION": "when_required",
        "NO_PROXY": "127.0.0.1",
        "no_proxy": "127.0.0.1",
    }.items():
        monkeypatch.setenv(key, value)
    process = subprocess.Popen(
        [
            SERVER,
            "serve",
            "s3",
            str(directory),
            "--config",
            str(config),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--addr",
            host,
            "--auth-key",
            f"{access},{secret}",
        ],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        deadline = time.monotonic() + 25
        while True:
            assert process.poll() is None, "local object server exited"
            try:
                with socket.create_connection(address, timeout=1):
                    break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError("local object server unavailable") from None
                time.sleep(0.1)
        client = boto3.client("s3")
        assert client.meta.endpoint_url == endpoint
        bucket = "titantrain-snapshots"
        client.create_bucket(Bucket=bucket)
        uri = f"s3://{bucket}/wire"
        with Checkpoints(tmp_path / "producer", Mesh(), keep=2, s3=uri) as producer:
            assert producer.mirror.client.meta.endpoint_url == endpoint
            for step in range(1, 4):
                producer.save(step, {"t": torch.arange(step * 127), "step": step})
            producer.finish()
            audit = producer.verify(all_generations=True)
            assert audit["valid"] and len(audit["generations"]) == 2
        newest = audit["newest_valid"]
        with Checkpoints(tmp_path / "consumer", Mesh(), s3=uri) as consumer:
            torch.testing.assert_close(consumer.restore()["t"], torch.arange(381))
            key = consumer.mirror.key(newest, "rank-000000.pt")
        client.put_object(Bucket=bucket, Key=key, Body=b"damaged")
        with Checkpoints(tmp_path / "cold", Mesh(), s3=uri) as cold:
            assert not cold.verify()["valid"]
            state = cold.restore()
            assert state["step"] == 2
            torch.testing.assert_close(state["t"], torch.arange(254))
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
