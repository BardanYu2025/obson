"""No torch, no fitted weights. Use training quotes only. No holding-out exceptions."""

from pathlib import Path
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def get():
    c = json.loads((ROOT / "configs/source.json").read_text())
    base = ROOT.parents[1] / c["base"]
    for name, sha in c["cache"].items():
        with (base / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == sha
    data = json.loads((base / "catalog.json").read_text())
    assert data["inputs"] == c["inputs"] and data["design"] == c["design"]
    a = np.memmap(base / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)])
    return a, data["runs"]
