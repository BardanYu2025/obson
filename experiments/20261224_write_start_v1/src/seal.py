from pathlib import Path
import hashlib, json, subprocess, platform
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check():
    if not __debug__:
        raise ValueError("enable assertions")
    assert np.__version__ == "2.3.3" and platform.python_version() == "3.13.18"

    def git(*cmd):
        return subprocess.check_output(["git", "-C", str(ROOT), *cmd]).decode().strip()

    commit = git("log", "-1", "--format=%H", "--", "release.json")
    assert (
        commit
        and git(
            "merge-base",
            "--is-ancestor",
            commit,
            "refs/remotes/origin/codex/babel-next",
        )
        == ""
    )
    assert (
        git("show", commit + ":" + git("rev-parse", "--show-prefix") + "release.json")
        == (ROOT / "release.json").read_text().strip()
    )
    for name, h in json.loads((ROOT / "release.json").read_text())["files"].items():
        assert sha(ROOT / name) == h
    return commit


def save(p, d):
    with p.open("x") as f:
        json.dump(d, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
