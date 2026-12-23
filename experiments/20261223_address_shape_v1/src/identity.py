"""Immutable inputs and atomic files."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


CFG = read(ROOT / "configs/protocol.json")
SOURCE = read(ROOT / "configs/binding.json")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify():
    import subprocess

    if not __debug__:
        raise RuntimeError("assertions required")
    meta = read(ROOT / "release.json")
    assert meta["id"] == ROOT.name
    for rel, h in meta["files"].items():
        assert sha(ROOT / rel) == h

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args]).decode().strip()

    rev = git("log", "-1", "--format=%H", "--", "release.json")
    assert rev
    git("merge-base", "--is-ancestor", rev, "refs/remotes/origin/codex/babel-next")
    assert (
        git("show", rev + ":" + git("rev-parse", "--show-prefix") + "release.json")
        == (ROOT / "release.json").read_text().strip()
    )
    return rev


def emit(name, values):
    p = ROOT / "reports" / "20261223_cpu" / name
    p.parent.mkdir(exist_ok=True, parents=True)
    out = json.dumps(values, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with p.open("x") as f:
        f.write(out)
