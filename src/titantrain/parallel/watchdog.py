"""Bound initialization of worker-owned process groups under a restart supervisor."""

from __future__ import annotations

import faulthandler
import os
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def bootstrap_deadline(seconds: int, owns_world: bool) -> Iterator[None]:
    """Exit a stalled torchrun worker, even if a native bootstrap call holds the GIL.

    The traceback timer is process-wide. Never replace it for single-process training,
    externally initialized groups or library callers outside a torchrun worker.
    """
    supervised = (
        owns_world
        and int(os.environ.get("WORLD_SIZE", "1")) > 1
        and bool(os.environ.get("TORCHELASTIC_RUN_ID"))
        and os.environ.get("TITANTRAIN_BOOTSTRAP_WATCHDOG", "1") == "1"
    )
    if not supervised:
        yield
        return
    faulthandler.dump_traceback_later(seconds, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()
