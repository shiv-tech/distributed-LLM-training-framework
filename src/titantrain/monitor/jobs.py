"""A small, single-controller launcher for trusted local torchrun profiles."""

from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from ..config import Config
from .files import atomic_json

SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")


def safe_path(root: Path, name: str) -> Path:
    if not SAFE_NAME.fullmatch(name):
        raise ValueError("invalid run name")
    path = root / name
    if path.is_symlink() or path.resolve().parent != root.resolve():
        raise ValueError("path escapes the run directory")
    return path


def read_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        return {}
    try:
        value = json.loads(path.read_bytes())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def tail(path: Path, limit: int) -> list[dict]:
    """Read a bounded suffix, ignoring torn lines and superseded steps after a restart."""
    if limit <= 0 or path.is_symlink() or not path.is_file():
        return []
    result: list[dict] = []
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        pos = stream.tell()
        floor = max(0, pos - 16 * 1024**2)
        carry = b""
        while pos > floor and len(result) < limit:
            size = min(65536, pos - floor)
            pos -= size
            stream.seek(pos)
            lines = (stream.read(size) + carry).split(b"\n")
            carry = lines.pop(0) if pos else b""
            for line in reversed(lines):
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or type(row.get("step")) is not int:
                    continue
                if not result or row["step"] < result[-1]["step"]:
                    result.append(row)
                    if len(result) == limit:
                        break
    return result[::-1]


class Registry:
    """Durable job ownership. Metrics and checkpoints remain in the run directory."""

    def __init__(self, root: Path, dsn: str | None = None):
        self.path, self.dsn = root / ".jobs.sqlite3", dsn
        with self.connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS titan_jobs (
                name TEXT PRIMARY KEY, profile TEXT NOT NULL, created DOUBLE PRECISION NOT NULL,
                status TEXT NOT NULL, exit_code INTEGER
            )""")

    @contextmanager
    def connect(self):
        if self.dsn:
            import psycopg

            with psycopg.connect(self.dsn) as conn:
                yield conn
        else:
            db = sqlite3.connect(self.path, timeout=10)
            try:
                with db:
                    yield db
            finally:
                db.close()

    def execute(self, query: str, params: tuple = (), read: bool = False):
        with self.connect() as db:
            cursor = db.execute(query.replace("?", "%s") if self.dsn else query, params)
            if read:
                return cursor.fetchone()
            return cursor.rowcount

    def create(self, name: str, profile: str) -> None:
        self.execute(
            "INSERT INTO titan_jobs(name,profile,created,status) VALUES(?,?,?,?)",
            (name, profile, time.time(), "queued"),
        )

    def get(self, name: str):
        return self.execute(
            "SELECT profile,status,exit_code FROM titan_jobs WHERE name=?", (name,), True
        )

    def set(self, name: str, status: str, code: int | None = None):
        self.execute(
            "UPDATE titan_jobs SET status=?,exit_code=? WHERE name=?", (status, code, name)
        )


class JobManager:
    def __init__(
        self, root: Path, profiles: Path | None = None, dsn: str | None = None, slots: int = 1
    ):
        self.root = root.resolve()
        if slots < 1:
            raise ValueError("TITANTRAIN_LOCAL_SLOTS must be positive")
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry = Registry(root, dsn)
        self.slots = slots
        self.profiles: dict[str, Path] = {}
        self.lock = threading.Lock()
        self.active: dict[str, int] = {}
        if profiles:
            for path in profiles.glob("*.toml"):
                if not path.is_symlink() and path.is_file() and SAFE_NAME.fullmatch(path.stem):
                    self.profiles[path.stem] = path.resolve()

    def launch(self, profile: str, existing: str | None = None) -> str:
        if profile not in self.profiles:
            raise ValueError("unknown profile")
        with self.lock:
            name = existing or f"{profile[:60]}-{secrets.token_hex(5)}"
            directory = safe_path(self.root, name)
            if name in self.active:
                raise ValueError("run already active")
            if existing:
                row = self.registry.get(name)
                if not row or row[0] != profile or row[1] not in {"failed", "interrupted"}:
                    raise ValueError("only failed or interrupted managed runs can resume")
                if not directory.is_dir():
                    raise ValueError("missing run directory")
            elif directory.exists():
                raise ValueError("run exists")
            cfg = Config.load(self.profiles[profile])
            world = cfg.parallel.world_size
            if sum(self.active.values()) + world > self.slots:
                raise ValueError("insufficient local process slots")
            if self.active and cfg.train.device != "cpu":
                raise ValueError("run one local GPU job at a time")
            if not existing:
                directory.mkdir()
                self.registry.create(name, profile)
            (directory / ".stop").unlink(missing_ok=True)
            args = [sys.executable, "-m"]
            if world > 1:
                args.extend(
                    [
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc-per-node",
                        str(world),
                        "--max-restarts",
                        "2",
                        "--module",
                    ]
                )
            args.extend(
                [
                    "titantrain",
                    "train",
                    "--config",
                    str(self.profiles[profile]),
                    "--set",
                    f"run.output={directory}",
                    "--set",
                    "run.resume=true",
                ]
            )
            self.active[name] = world
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("TITANTRAIN_ADMIN_")
                and k not in {"TITANTRAIN_DSN", "TITANTRAIN_READ_TOKEN"}
            }
            env.setdefault("TORCH_DISABLE_SHARE_RDZV_TCP_STORE", "1")
            atomic_json(directory / "status.json", {"state": "queued", "time": time.time()})
            try:
                with (directory / "launcher.log").open("ab") as stdout:
                    process = subprocess.Popen(
                        args,
                        stdin=subprocess.DEVNULL,
                        stdout=stdout,
                        stderr=subprocess.STDOUT,
                        shell=False,
                        env=env,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
            except OSError:
                del self.active[name]
                self.registry.set(name, "failed")
                atomic_json(directory / "status.json", {"state": "failed", "time": time.time()})
                raise
            self.registry.set(name, "running")
            threading.Thread(target=self._watch, args=(name, process), daemon=True).start()
            return name

    def _watch(self, name: str, process: subprocess.Popen):
        code = process.wait()
        directory = safe_path(self.root, name)
        with self.lock:
            self.active.pop(name, None)
            status = read_json(directory / "status.json")
            state = status.get("state", "failed")
            if code or state not in {"completed", "interrupted"}:
                state = "failed"
                atomic_json(
                    directory / "status.json",
                    {**status, "state": state, "time": time.time(), "exit_code": code},
                )
            self.registry.set(name, state, code)

    def stop(self, name: str) -> None:
        with self.lock:
            row = self.registry.get(name)
            if not row or row[1] != "running":
                raise ValueError("run is not active")
            directory = safe_path(self.root, name)
            # Rank zero publishes the outcome before the launcher exits. The
            # registry may still say "running" while _watch waits for cleanup.
            if read_json(directory / "status.json").get("state") in {"completed", "interrupted"}:
                raise ValueError("run is not active")
            (directory / ".stop").touch(exist_ok=True)
            self.registry.set(name, "stopping")
