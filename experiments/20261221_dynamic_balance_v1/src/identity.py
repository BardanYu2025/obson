import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs/protocol.json").read_text())


def seal():
    r = json.loads((ROOT / "release.json").read_text())
    assert r["id"] == ROOT.name and __debug__
    for k, h in r["files"].items():
        assert hashlib.sha256((ROOT / k).read_bytes()).hexdigest() == h
