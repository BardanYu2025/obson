"""Check sealed local sources."""

from pathlib import Path
import hashlib
import json


ROOT = Path(__file__).resolve().parents[1]
BIG = dict(d=512, heads=8)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def verify():
    for name, h in json.loads((ROOT / "release.json").read_text())["files"].items():
        if sha(ROOT / name) != h:
            raise ValueError(name)
    return sha(ROOT / "release.json")
