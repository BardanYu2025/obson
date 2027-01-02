"""One locked matrix of algebraic alternatives. Never executes real network weights."""

import sys
from pathlib import Path
import numpy as np
from base import read, sha, ROOT, ensure, digest, save
from windows import collect
from samples import fields
from calibration import calibrate, SIZES, bridge
from transport import direct, restore, encode, fit, predict
from score import audit


def artificial():
    # Witness of 251 and its reflection. No opening jump.
    c = np.repeat([0.0, 1.0, 0.0, -1.0, -2.0, -1.0, 0.0], [1, 32, 1, 8, 8, 8, 6])
    c = np.stack([c, -c])
    o = np.pad(c[:, :-1], ((0, 0), (1, 0)))
    p = np.stack([o, (o + c) / 2 + 1, (o + c) / 2 - 1, c], -1)
    x = fields(p)
    y = bridge(c)
    results = {}
    for name, q in [
        ("bare_time", (np.pi / 96, 0.0, 0.0)),
        ("quarter", (0.0, np.pi / 2, 0.0)),
        ("time", (np.pi / 96, 0.0, 1.0)),
        ("alias", (0.0, np.pi, 0.0)),
    ]:
        z = encode(x, q)
        err = float(abs(restore(z, q) - p).max())
        exact = direct(x, q)[:, [0, 2, 3]]
        # Symmetric two-point support. Ignore sub-1e-10 numerical differences.
        v = np.round(exact, 10)
        equal = bool(np.array_equal(v[0], v[1]))
        residual = float(
            np.square(y - predict(v, fit(v, y))).sum() / np.square(y).sum()
        )
        ensure(
            err < 0.0001
            and equal == (name in ("bare_time", "alias"))
            and abs(residual - int(equal)) < 1.0e-9,
            "known rotation",
        )
        scaled = direct(2 * x, (q[0], q[1] / 2, q[2]))
        ensure(np.allclose(scaled, 2 * direct(x, q)), "amplitude identity")
        results[name] = dict(
            max_bp=err, same=equal, mse_ratio=residual, read=exact.tolist()
        )
    return results


def main(tape, pack, out):
    ensure(not out.exists(), "output exists")
    rel = ROOT / "release.json"
    for f, h in read(rel)["files"].items():
        ensure(sha(ROOT / f) == h, f)
    toy = artificial()
    panels = collect(tape, pack)
    ids = {k: digest([[p, c, i] for p, c, i, _ in rows]) for k, rows in panels.items()}
    ensure(ids == read(ROOT / "configs/addresses.json"), "addresses")
    qs, heads, early = calibrate(panels["early"])
    ensure(len(early["grid"]) == 1040, "schedule")
    print("Locked from early only", qs, flush=True)
    scores = {}
    records = read(ROOT / "configs/queries.json")
    for j, group in enumerate(("later", "other")):
        for n in SIZES:
            row = audit(panels[group], n, qs, heads[n], early, 1240 + j + n)
            key = group + str(n)
            ensure(row["addresses"] == records[key], "changed session")
            scores[key] = row
            print(key, row["n"], row["eligible"], row["increment"], flush=True)
    gates = {
        k: all(t[k] for t in scores.values())
        for k in ("eligible", "weak", "increment", "transfer")
    }
    gates["selected"] = qs["free"][1] != 0
    gates["precision"] = all(
        t["price"][k]["passed"]
        for t in scores.values()
        if t["price"]
        for k in ("time", "both")
    )
    save(
        out,
        dict(
            release=sha(rel),
            addresses=ids,
            artificial=toy,
            early=early,
            panels=scores,
            gates=gates,
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
