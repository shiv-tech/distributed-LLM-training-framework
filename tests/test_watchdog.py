import os
import subprocess
import sys
from pathlib import Path

import pytest

from titantrain.parallel.watchdog import bootstrap_deadline


def test_watchdog_scope_and_cancellation(monkeypatch):
    scheduled = []
    monkeypatch.setattr(
        "faulthandler.dump_traceback_later",
        lambda seconds, exit: scheduled.append((seconds, exit)),
    )
    monkeypatch.setattr(
        "faulthandler.cancel_dump_traceback_later", lambda: scheduled.append("cancel")
    )
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("TITANTRAIN_BOOTSTRAP_WATCHDOG", "1")
    monkeypatch.delenv("TORCHELASTIC_RUN_ID", raising=False)
    with bootstrap_deadline(15, True):
        pass
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "test")
    with bootstrap_deadline(15, False):
        pass
    monkeypatch.setenv("WORLD_SIZE", "1")
    with bootstrap_deadline(15, True):
        pass
    assert not scheduled
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(RuntimeError, match="bootstrap"), bootstrap_deadline(15, True):
        assert scheduled == [(15, True)]
        raise RuntimeError("bootstrap failed")
    assert scheduled == [(15, True), "cancel"]
    monkeypatch.setenv("TITANTRAIN_BOOTSTRAP_WATCHDOG", "0")
    with bootstrap_deadline(15, True):
        pass
    assert len(scheduled) == 2


def test_stalled_worker_exits_with_traceback():
    # Only this isolated child registers an actual fatal traceback timer.
    code = """
import time
from titantrain.parallel.watchdog import bootstrap_deadline
with bootstrap_deadline(1, True):
    time.sleep(30)
"""
    env = dict(os.environ)
    env.update(
        WORLD_SIZE="2",
        TORCHELASTIC_RUN_ID="timeout-test",
        TITANTRAIN_BOOTSTRAP_WATCHDOG="1",
        PYTHONPATH=os.pathsep.join([str(Path("src").resolve()), env.get("PYTHONPATH", "")]),
    )
    worker = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert worker.returncode != 0
    assert "Timeout" in worker.stderr and "<string>" in worker.stderr
