"""Two algebraic controls and single-record inversion stress. Synthetic vectors only."""

import json
from pathlib import Path
import sys
import numpy as np
from audit import ROOT, read, ensure, sha


def twist(x, basis, alpha):
    # Each triple has a learned control direction and a ray plane.
    r = np.linalg.norm(x, axis=1, keepdims=True)
    a, b, c = np.split(x @ basis, 3, axis=1)
    angle = alpha * a / np.where(r > 0, r, 1.0)
    s = np.sin(angle)
    d = -2 * np.sin(angle * 0.5) ** 2
    delta = np.column_stack((b * d - c * s, b * s + c * d))
    return x + delta @ basis[:, a.shape[1] :].T


def cosine(x):
    z = x / np.linalg.norm(x, axis=1, keepdims=True)
    return z @ z.T


def check():
    for p, h in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / p) == h, p)
    signs = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]], dtype=float)
    y = signs.prod(1)
    x = np.column_stack((signs, np.zeros(4)))
    axis = np.eye(3)
    base = cosine(x)
    fixed = cosine(x @ np.roll(axis, 1, axis=1))
    ensure(np.allclose(base, fixed), "fixed rotation")
    rotated = twist(x, axis, 1.0)
    ensure(np.allclose(twist(rotated, axis, -1.0), x), "inverse")
    h = y @ rotated / 4
    ensure(np.isclose(h[2], np.sin(1 / np.sqrt(2))), "interaction")
    same = cosine(rotated)[0, 3]
    other = cosine(rotated)[0, 1:3].mean()
    ensure(same < other, "unconditional metric counterexample")
    # One scalar per label with vanishing nuisance can trivially win sign alignment.
    single = y[:, None]
    ensure(np.array_equal(cosine(single), np.outer(y, y)), "rank-one solution")
    rng = np.random.default_rng(19901)
    basis = np.linalg.qr(rng.standard_normal((4093, 96)))[0]
    sample = rng.standard_normal((96, 4093)) * np.geomspace(1e-4, 1e4, 96)[:, None]
    active = rng.standard_normal((96, 96)) @ basis.T
    stat = {}
    for name, values in (("full", sample), ("in_planes", active)):
        v = values.astype("f4")
        out = twist(v.astype("f8"), basis, 1.0).astype("f4")
        back = twist(out.astype("f8"), basis, -1.0).astype("f4")
        rel = np.linalg.norm((back.astype("f8") - v), axis=1) / np.linalg.norm(
            v.astype("f8"), axis=1
        )
        norm = np.max(
            np.abs(
                np.linalg.norm(out.astype("f8"), axis=1)
                / np.linalg.norm(v.astype("f8"), axis=1)
                - 1
            )
        )
        stat[name] = dict(
            worst_relative=rel.max().item(),
            norm_error=norm.item(),
            bitwise=int((back == v).all(1).sum()),
        )
    return dict(
        release=sha(ROOT / "release.json"),
        synthetic_only=True,
        interaction=h.tolist(),
        same=float(same),
        other=float(other),
        rank_one=True,
        stress=stat,
        passed=all(i["worst_relative"] <= 1e-6 for i in stat.values()),
    )


if __name__ == "__main__":
    result = check()
    with Path(sys.argv[1]).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result)
