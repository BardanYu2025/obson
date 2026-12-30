"""Independent retrieval audit helpers."""

import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(p, data):
    with p.open("x") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def verify():
    r = ROOT / "release.json"
    for k, h in read(r)["files"].items():
        ensure(sha(ROOT / k) == h, k)
    return sha(r)


def norm(x):
    den = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(den > 1e-12, den, 1.0) * (den > 1e-12)


def quiet(x):
    c = x[:, :, 3]
    hi = x[:, :, 1].max(1)
    lo = x[:, :, 2].min(1)
    side = np.sign(2 * c - hi[:, None] - lo[:, None])
    index = np.maximum.accumulate(np.where(side != 0, np.arange(c.shape[1]), 0), axis=1)
    live = np.take_along_axis(side, index, axis=1)
    return (4 * np.abs(c[:, -1] - x[:, 0, 0]) <= hi - lo) & (
        (live[:, 1:] * live[:, :-1] < 0).sum(1) >= 4
    )
