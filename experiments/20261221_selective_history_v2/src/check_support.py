"""Real training split only: count testable questions, sharpness, storage. No model calls."""

import os, json, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .address import parents
from .identity import ROOT, SOURCE, release, revision, sha, save
from .data import pack_grid, digest
from .questions import find_wicks, WICK_GROUPS
from .size import bounds


def support(rows, ix):
    ix = np.unique(ix)
    keys, n = np.unique([rows[j][2] for j in ix], return_counts=True)
    return dict(
        parents=len(ix),
        blocks=len(keys),
        effective=float(n.sum() ** 2 / (n @ n)),
        products=len(set(rows[j][0] for j in ix)),
    )


def main():
    identity = release()
    rev = revision()
    path = Path(os.environ["BABEL_CACHE"])
    for f, h in SOURCE["cache"].items():
        assert sha(path / f) == h
    a = np.memmap(path / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)])
    rows = parents(a, json.loads((path / "catalog.json").read_text())["runs"], "train")
    reserved = set(np.unique([j[2] for j in rows])[:24])
    rows = [j for j in rows if j[2] not in reserved]
    ref = SOURCE["train_fn"]
    assert (
        hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
        == ref["addresses"]
    )
    idx = np.array([r[3:5] for r in rows])
    g = np.rint(
        (1e4 * np.log(a["x"][idx[:, :, None] + np.arange(735), :4])) * 100
    ).astype("i8")
    assert digest(g) == ref["grid"]
    b = np.concatenate([bounds(pack_grid(g[j : j + 32])) for j in range(0, len(g), 32)])
    output = dict(
        source=ref,
        release=identity,
        commit=rev,
        storage=dict(
            mean=float(b.mean()),
            max=int(b.max()),
            count=b.size,
            above=int((b > 3072).sum()),
        ),
        panels={},
    )
    pos = np.arange(512)
    for label, far, down in WICK_GROUPS:
        w = find_wicks(SimpleNamespace(grid=g), far, 20000, down)
        i, t, s, at, pre, post = w.T
        z = g[i[:, None], s[:, None], t[:, None] + pos]
        if down:
            z = -z[:, :, [0, 2, 1, 3]]
        n = 511 if far else 32
        q = np.arange(len(z))
        h = z[:, 511 - n : 511, 1]
        x = h.max(1)
        assert np.array_equal(x, z[q, at, 1])
        old = np.maximum(z[q, at, 0], z[q, at, 3])
        alt = np.maximum(np.partition(h, -2, axis=1)[:, -2], old)
        terminal = z[:, -1, [1, 3]]
        role = lambda v: (terminal <= v[:, None]).sum(1)
        assert np.array_equal(role(x), pre) and np.array_equal(role(alt), post)
        # Set a second historical high equal to the original. All other fields remain unchanged.
        c = h.copy()
        u = at - (511 - n)
        c[q, (u + n // 2) % n] = x
        c[q, u] = old
        assert np.array_equal(role(c.max(1)), pre)
        assert (pre != post).all()

        # One grid unit is preserved after continuous encoding even at a tie.
        def read(x):
            v = x[:, None] - terminal
            return (np.rint(255 * v / (1 + abs(v))) >= 0).sum(1)

        assert np.array_equal(read(x), pre) and np.array_equal(read(alt), post)
        tie = ((terminal == x[:, None]) | (terminal == alt[:, None])).any(1)
        output["panels"][label] = dict(
            **support(rows, i),
            queries=len(w),
            tie=int(tie.sum()),
            one_grid=int(((x - alt) == 1).sum()),
            changed_control=0,
            strict=support(rows, i[~tie]),
            bound_decoded=len(w),
        )
    # Natural order test. Earliest full-span extreme, eight bars on each side available.
    # Earlier or later two closes higher among the next four, no terminal price used.
    order = {}
    for sign in (1, -1):
        ids = []
        counts = np.zeros(2, dtype=int)
        for k in range(0, len(g), 256):
            x = g[k : k + 256, :, :512]
            r = np.arange(len(x))
            for side in (0, 1):
                pi = x[:, side]
                vals = sign * pi[:, :511, 1 if sign == 1 else 2]
                at = vals.argmax(1)
                ok = (
                    (at >= 8)
                    & (at <= 502)
                    & ((vals == vals.max(1, keepdims=True)).sum(1) == 1)
                )
                fut = (
                    pi[r[:, None], at[:, None].clip(8, 502) + np.arange(1, 5), 3] * sign
                )
                delta = fut[:, :2].sum(1) - fut[:, 2:].sum(1)
                ok &= delta != 0
                ids.extend((r[ok] + k).tolist())
                counts += np.bincount((delta[ok] > 0).astype(int), minlength=2)
        order[str(sign)] = dict(**support(rows, ids), counts=counts.tolist())
    output["order"] = order
    out = ROOT / "runs/screen/support.json"
    assert not out.exists()
    save(out, output)
    print(json.dumps(output))


if __name__ == "__main__":
    main()
