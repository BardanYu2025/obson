import json
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(f):
    return Path(f).read_text(encoding="utf8")


def load(f):
    return json.loads(read(f))


PLAN = load(ROOT / "configs/plan.json")
SOURCE = load(ROOT / "configs/source.json")
OUT = ROOT / "runs"


def sha(f):
    with Path(f).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify():
    m = load(ROOT / "release.json")
    if m["id"] != ROOT.name or set(m["files"]) != {
        f.relative_to(ROOT).as_posix()
        for f in ROOT.rglob("*")
        if f.is_file()
        and f.name != "release.json"
        and not set(f.relative_to(ROOT).parts)
        & {"reports", "runs", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv"}
    }:
        raise ValueError("inventory")
    for k, h in m["files"].items():
        if sha(ROOT / k) != h:
            raise ValueError(k)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    commit = git("log", "-1", "--format=%H", "--", "release.json").decode().strip()
    if (
        not commit
        or git("show", commit + ":experiments/" + ROOT.name + "/release.json")
        != (ROOT / "release.json").read_bytes()
    ):
        raise ValueError("unpublished")
    git("merge-base", "--is-ancestor", commit, "refs/remotes/origin/codex/babel-next")
    return dict(commit=commit, release=sha(ROOT / "release.json"))


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
