import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ensure(test, key):
    if not test:
        raise ValueError(key)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal():
    ensure(__debug__, "no -O")
    info = json.loads((ROOT / "release.json").read_text())
    ensure(info["id"] == ROOT.name, "wrong release")
    for name, digest in info["files"].items():
        ensure(sha(ROOT / name) == digest, name)
    return sha(ROOT / "release.json")
