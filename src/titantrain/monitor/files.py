"""On-disk conventions shared by workers and the control plane."""

import json
import os
import re
from pathlib import Path

CHECKPOINT_TAG = re.compile(r"step-[0-9]{12,}-[0-9]{16,}")


def atomic_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(f".{os.getpid()}.tmp")
    stage.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(stage, path)
