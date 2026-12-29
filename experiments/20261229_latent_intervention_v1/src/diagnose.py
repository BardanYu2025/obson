"""Fixed, CPU-only counterexamples and quote arithmetic. No fitted estimators."""

from pathlib import Path
import sys
import json
import hashlib
import numpy as np
from checks import ROOT, seal
from panels import windows

SPANS = (96, 192, 384)
WIDTH = 8
BATCH = 256


def diff(x):
    """Corners are 00, 01, 10, 11. Subtract in float64."""
    a, b, c, d = np.asarray(x, dtype=np.float64)
    return (d - c) - (b - a)


def hinge(a, b):
    return np.maximum(b - a, 0.0)


def algebra():
    # The first coordinates denote two known extrema; unmodified fields are implicit.
    a = np.array([102, 102, 108, 108], float)
    b = np.array([101, 105, 101, 105], float)
    r = hinge(a, b)
    z = np.stack((a, b, r), axis=1)
    assert np.array_equal(diff(z), [0, 0, -3])

    def decode(v, strength):
        x, y, t = v.T
        return y + strength * (t - hinge(x, y))

    # A structurally meaningless product can have exactly the same direction.
    prod = [float(diff(a * t)) for t in (b, b - 10)]
    assert prod == [24, 24]
    assert diff(hinge(a, b - 10)) == 0
    # Two decoders agree at every encoded record. Off the encoded graph,
    # either adding a response or subtracting it can make them disagree.
    transferred, erased = z[0].copy(), z[1].copy()
    transferred[2] += z[1, 2]
    erased[2] = 0
    models = []
    for k in (0, 1, 4):
        assert np.array_equal(decode(z, k), b)
        models.append(
            dict(
                gain=k,
                inject=decode(transferred, k) - b[0],
                erase=decode(erased, k) - b[1],
            )
        )
    # Equal input pairs, equal predictions even with a fully bijective code:
    # v=b+max(b-a,0) has inverse b=v-max(v-a,0)/2.
    c = b + r
    assert np.array_equal(c - hinge(a, c) / 2, b)
    assert diff(b) == 0 and diff(c) == -3
    return dict(
        early=a.tolist(),
        late=b.tolist(),
        cross=diff(r),
        placebo=diff(hinge(a, b - 10)),
        product=prod,
        same_encoder_different_extensions=models,
        bijective_difference=[diff(b), diff(c)],
        linear_single_alignment=float(np.sign((b[1] - b[0]) * (b[3] - b[2]))),
    )


def sites(q, start, stop, side):
    # Integer quote codes. Downside is measured in the direction of -low.
    col = 1 if side == 1 else 2
    body = np.maximum(side * q[:, :, 0], side * q[:, :, 3])
    field = side * q[:, :, col]
    focus = stop - WIDTH
    row = np.arange(len(q))
    at = focus + field[:, focus:stop].argmax(1)
    top = field[row, at]
    candidates = field[:, start:focus]
    valid = body[:, start:focus] <= top[:, None]
    donor = start + np.where(valid, candidates, np.iinfo("i8").min).argmax(1)
    new = field[row, donor]
    ok = (new > top) & (body[row, donor] <= top)
    return at, donor, ok


def design(q, n, side):
    assert n in SPANS and side in (1, -1)
    j = 512 - n // 2
    a, u, first = sites(q, 512 - n, j, side)
    b, v, second = sites(q, j, 512, side)
    ok = first & second
    loc = np.stack([a, u, b, v], 1)[ok]
    assert (loc[:, 1] < loc[:, 0]).all() and (loc[:, 3] < loc[:, 2]).all()
    assert (loc[:, 0] < loc[:, 3]).all()
    vals = side * q[ok][np.arange(len(loc))[:, None], loc, 1 if side == 1 else 2]
    a0, a1, b0, b1 = vals.T
    assert (a0 < a1).all() and (b0 < b1).all()
    tied = (a0 == b0) | (a0 == b1) | (a1 == b0) | (a1 == b1)
    # A real change in crossing the reference as a function of BOTH switches.
    changes = (b0 > a0).astype(int) + (b1 > a0) + (b0 > a1) + (b1 > a1)
    signal = (~tied) & ((changes == 1) | (changes == 3))
    null = (~tied) & ((changes == 0) | (changes == 4))
    y = side * np.log(np.abs(vals).astype(float))
    overlap = np.maximum(0, np.minimum(y[:, 1], y[:, 3]) - np.maximum(y[:, 0], y[:, 2]))
    corners = [hinge(y[:, i], y[:, j]) for i in (0, 1) for j in (2, 3)]
    assert np.max(np.abs(overlap + diff(corners)), initial=0) < 1.0e-12
    assert (overlap[signal] > 0).all() and (overlap[null] == 0).all()
    return (
        ok,
        loc,
        dict(switch=signal, separated=null, tie=tied, nested=(~tied) & (changes == 2)),
    )


def intervention(q, loc, side, first, last, exchange):
    y = q.copy()
    row = np.arange(len(q))
    col = 1 if side == 1 else 2
    for on, (i, j) in [(first, (0, 1)), (last, (2, 3))]:
        if on:
            p, r = loc[:, i], loc[:, j]
            y[row, p, col] = q[row, r, col]
            if exchange:
                y[row, r, col] = q[row, p, col]
    assert (y[..., 1] >= np.maximum(y[..., 0], y[..., 3])).all()
    assert (y[..., 2] <= np.minimum(y[..., 0], y[..., 3])).all()
    assert np.array_equal(y[:, :, [0, 3]], q[:, :, [0, 3]])
    return y


def features(q):
    # NumPy reproduction of price coordinates, not a call to the real model.
    x = q.astype("f8") / 1e4
    log = 1.0e4 * np.log(x / x[:, :1, :1])
    step = np.abs(log[:, 1:, 0] - log[:, :-1, 3])
    s = ((log[:, :, 1] - log[:, :, 2]).sum(1) + step.sum(1)) / 512
    s = np.where(s == 0, 1.0, s).astype("f4")
    return s, (log / s[:, None, None]).astype("f4")


def check(q, loc, side, exchange):
    scale, views = [], []
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        v = intervention(q, loc, side, a, b, exchange)
        s, y = features(v)
        scale.append(s)
        views.append(y)
    same = (np.stack(scale) == scale[0]).all(0)
    z = np.stack(views).astype("f8").reshape(4, len(q), 2048)

    def norm(t):
        return np.linalg.norm(t, axis=1)

    extent = norm(z[1] - z[0]) + norm(z[2] - z[0])
    assert (extent > 0).all()
    ratio = norm(diff(z)) / extent
    if exchange:
        assert (ratio[same] == 0).all()
    return same, ratio


def support(summary, ix, row, product, end):
    chosen = ix[row]
    blocks = end[chosen] // (28 * 1440)
    keys, count = np.unique(blocks, return_counts=True)
    eff = float(len(chosen) ** 2 / (count @ count)) if len(keys) else 0.0
    p = len(np.unique(product[chosen]))
    summary.update(
        n=len(chosen),
        products=p,
        blocks=len(keys),
        effective=eff,
        sufficient=bool(len(chosen) >= 60 and p >= 6 and eff >= 12),
    )


def cell(tape, data, n, side):
    index = data["index"]
    product, _, end = data["calendar"]
    rows = []
    for j in range(0, len(index), BATCH):
        ids = np.arange(j, min(len(index), j + BATCH))
        q = tape[index[ids, None] + np.arange(512), 1:]
        ok, loc, masks = design(q, n, side)
        if not ok.any():
            continue
        q = q[ok]
        same, paired = check(q, loc, side, True)
        _, ordinary = check(q, loc, side, False)
        rows.append((ids[ok], loc, same, paired, ordinary, *masks.values()))
    if not rows:
        return dict(total=len(index), possible=0, passed=False)
    ix, loc, same, paired, ordinary, *keys = [
        np.concatenate(t) for t in zip(*rows, strict=True)
    ]
    out = dict(
        total=len(index),
        possible=len(ix),
        changed_scale=int((~same).sum()),
        same_scale_max_ratio=float(paired[same].max(initial=0)),
        naive_nonzero=int((ordinary > 0).sum()),
        naive_ratio_quantiles=np.quantile(ordinary, [0.5, 0.95, 1.0]).tolist(),
    )
    for tag, m in zip(masks, keys, strict=True):
        out[tag] = {}
        support(out[tag], ix, m & same, product, end)
    fixed = np.column_stack([index[ix], loc, same, *keys]).astype("<i8")
    out["identity"] = hashlib.sha256(fixed.tobytes()).hexdigest()
    out["passed"] = bool(out["switch"]["sufficient"] and out["separated"]["sufficient"])
    return out


def audit(folder):
    result = dict(release=seal(), analytic=algebra(), periods={})
    tape, data = windows(Path(folder))
    for name, d in zip(("early", "late"), data, strict=True):
        d.pop("log")
        result["periods"][name] = {}
        for n in SPANS:
            for side in (1, -1):
                key = str(n) + ("H" if side == 1 else "L")
                row = cell(tape, d, n, side)
                result["periods"][name][key] = row
                print(
                    name,
                    key,
                    row.get("switch", {}).get("n"),
                    row.get("separated", {}).get("n"),
                    row["passed"],
                    flush=True,
                )
    result["support_complete"] = all(
        r["passed"] for group in result["periods"].values() for r in group.values()
    )
    path = ROOT / "runs" / "audit.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False, default=lambda v: v.item())


if __name__ == "__main__":
    audit(sys.argv[1])
