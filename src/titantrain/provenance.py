"""Identify the actual Python package behind a training run or benchmark."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

from . import __version__

PACKAGE = Path(__file__).resolve().parent


def revision() -> str | None:
    """Prefer the build revision, then the package's checkout. Never use the caller's cwd."""
    if value := os.environ.get("TITANTRAIN_REVISION"):
        return value
    root = PACKAGE.parent.parent
    if PACKAGE.parent.name != "src" or not (root / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
            env={
                k: v
                for k, v in os.environ.items()
                if k not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR"}
            },
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def source_digest() -> str | None:
    """Hash relative names and contents, including uncommitted edits in an editable install."""
    digest = hashlib.sha256()
    try:
        files = sorted(PACKAGE.rglob("*.py"), key=lambda p: p.relative_to(PACKAGE).as_posix())
        for path in files:
            name = path.relative_to(PACKAGE).as_posix().encode()
            data = path.read_bytes().replace(b"\r\n", b"\n")
            for part in (name, data):
                digest.update(len(part).to_bytes(8, "big"))
                digest.update(part)
    except OSError:
        return None
    return digest.hexdigest() if files else None


def provenance() -> dict[str, str | None]:
    return {"version": __version__, "revision": revision(), "source_sha256": source_digest()}
