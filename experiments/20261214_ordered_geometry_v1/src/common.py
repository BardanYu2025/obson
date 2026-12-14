"""Experiment-local paths, integrity checks and atomic publication."""

import hashlib
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESIGN = json.loads((ROOT / "configs/design.json").read_text())
MARKET = json.loads((ROOT / "configs/market-source.json").read_text())
EVALUATION = json.loads((ROOT / "configs/evaluation.json").read_text())
BLOCK_DAYS = EVALUATION["market_block_days"]
SPLITS = ("train", "calibration", "development", "final")
FIELDS = ("open", "high", "low", "close", "volume", "open_oi", "close_oi")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix="." + path.name)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, obj):
    with atomic(path) as tmp:
        tmp.write_text(
            json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            + "\n"
        )


def release():
    path = ROOT / "release.json"
    manifest = json.loads(path.read_text())
    if (
        manifest["id"] != "20261214_ordered_geometry_v1"
        or manifest["schema"] != "babel.experiment.release.v1"
    ):
        raise ValueError("Wrong release identity")
    if any(
        p.relative_to(ROOT).as_posix() not in manifest["files"]
        for p in (ROOT / "src").rglob("*.py")
    ):
        raise ValueError("Extra Python implementation")
    for name, wanted in manifest["files"].items():
        if (ROOT / name).is_symlink() or ROOT not in (ROOT / name).resolve().parents:
            raise ValueError("Unexpected source link")
        if sha(ROOT / name) != wanted:
            raise ValueError(f"Published file changed: {name}")
    return sha(path)


def release_commit():
    # The immutable release commit is stable across unrelated branch updates or a resume.
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    prefix = git("rev-parse", "--show-prefix").decode().strip()
    path = prefix + "release.json"
    if git("show", "HEAD:" + path) != (ROOT / "release.json").read_bytes():
        raise ValueError("Installed release differs from the checked out commit")
    revision = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    git("merge-base", "--is-ancestor", revision, "refs/remotes/origin/codex/babel-next")
    return revision
