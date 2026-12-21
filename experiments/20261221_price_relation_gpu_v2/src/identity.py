"""Immutable inputs and atomic files."""

import hashlib
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


CFG = read(ROOT / "configs/protocol.json")
SOURCE = read(ROOT / "configs/binding.json")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, stamp):
    if (
        not path.is_file()
        or path.stat().st_size != stamp["bytes"]
        or sha(path) != stamp["sha256"]
    ):
        raise ValueError(f"Invalid file or SHA mismatch: {path}")


@contextmanager
def atomic(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".writing-", dir=p.parent)
    os.close(fd)
    try:
        yield Path(name)
        os.replace(name, p)
    finally:
        Path(name).unlink(missing_ok=True)


def save(p, value):
    with atomic(p) as t:
        t.write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)
            + "\n"
        )


def release():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    file = ROOT / "release.json"
    spec = read(file)
    if (
        spec["id"] != "20261221_price_relation_gpu_v2"
        or spec["schema"] != "babel.experiment.release.v1"
    ):
        raise ValueError("Wrong release")
    for k, h in spec["files"].items():
        f = ROOT / k
        if f.is_symlink() or ROOT not in f.resolve().parents or sha(f) != h:
            raise ValueError(k)
    sources = {s.relative_to(ROOT).as_posix() for s in (ROOT / "src").rglob("*.py")}
    if sources - set(spec["files"]):
        raise ValueError("Additional source files")
    return sha(file)


def revision():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    ref = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    if (
        not ref
        or git(
            "show",
            ref
            + ":"
            + git("rev-parse", "--show-prefix").decode().strip()
            + "release.json",
        )
        != (ROOT / "release.json").read_bytes()
    ):
        raise ValueError("Expected published release")
    # Bundle import fast-forwards the same published remote-tracking ref.
    git("merge-base", "--is-ancestor", ref, "HEAD")
    git("merge-base", "--is-ancestor", ref, "refs/remotes/origin/codex/babel-next")
    return ref
