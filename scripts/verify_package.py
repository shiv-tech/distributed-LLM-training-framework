"""Check a built sdist and wheel against this checkout without importing the package."""

import argparse
import base64
import csv
import hashlib
import io
import subprocess
import tarfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def verify(directory: Path) -> dict[str, int]:
    with (ROOT / "pyproject.toml").open("rb") as source:
        version = tomllib.load(source)["project"]["version"]
    name = f"titantrain-{version}"
    filenames = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    tracked = {p.decode() for p in filenames.split(b"\0") if p}
    if "pyproject.toml" not in tracked:
        raise ValueError("run from a complete source checkout")
    sources = {p.removeprefix("src/") for p in tracked if p.startswith("src/titantrain/")}
    with tarfile.open(directory / f"{name}.tar.gz", "r:gz") as archive:
        contents = set()
        for entry in archive:
            path = PurePosixPath(entry.name)
            if not path.is_relative_to(name) or ".." in path.parts:
                raise ValueError(f"unexpected package path {path}")
            if entry.isdir():
                continue
            leaf = path.relative_to(name).as_posix()
            if not entry.isfile() or leaf in contents:
                raise ValueError(f"unexpected tar member {leaf}")
            contents.add(leaf)
            if leaf in tracked:
                data = archive.extractfile(entry)
                if data is None or data.read() != (ROOT / leaf).read_bytes():
                    raise ValueError(f"source mismatch for {leaf}")
            elif not (
                leaf.startswith("src/titantrain.egg-info/") or leaf in {"PKG-INFO", "setup.cfg"}
            ):
                raise ValueError(f"untracked source included in archive {leaf}")
        if omitted := tracked - contents:
            raise ValueError(f"source distribution omits {sorted(omitted)}")
    with zipfile.ZipFile(directory / f"{name}-py3-none-any.whl") as wheel:
        paths = wheel.namelist()
        meta = name + ".dist-info/"
        if (
            len(paths) != len(set(paths))
            or set(p for p in paths if not p.startswith(meta)) != sources
        ):
            raise ValueError(
                "wheel must contain exactly the tracked Python package and its metadata"
            )
        if wheel.read(meta + "licenses/LICENSE") != (ROOT / "LICENSE").read_bytes():
            raise ValueError("unexpected wheel license")
        if b"titantrain = titantrain.cli:main" not in wheel.read(meta + "entry_points.txt"):
            raise ValueError("missing command line entry point")
        for path in sources:
            if wheel.read(path) != (ROOT / "src" / path).read_bytes():
                raise ValueError(f"wheel source mismatch for {path}")
        record = meta + "RECORD"
        rows = list(csv.reader(io.StringIO(wheel.read(record).decode())))
        if sorted(row[0] for row in rows) != sorted(paths):
            raise ValueError("wheel RECORD does not cover the archive")
        for path, checksum, size in rows:
            if path == record:
                continue
            data = wheel.read(path)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            if checksum != f"sha256={digest}" or size != str(len(data)):
                raise ValueError(f"invalid wheel RECORD for {path}")
    return {"tracked": len(tracked), "modules": len(sources), "wheel_files": len(paths)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "dist")
    print(verify(parser.parse_args().directory))
