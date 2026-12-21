"""Address and arithmetic gates. No market model calls here."""

import hashlib
import json

import numpy as np

from .data import collect, digest, market, plan
from .grid import turns
from .identity import CFG, ROOT, read
from .size import all_sizes
from .wicks import WICK_GROUPS, find_wicks


def accuracy(p):
    # Each eligible center once. Centers 8..510 are shared by offsets 0..7.
    left = turns(p.raw[..., 3].reshape(-1, 735))
    right = turns(p.grid[..., 3].reshape(-1, 735), 50)
    total = left != 0
    common = total[:, 7:510]
    good = left == right
    assert p.err <= 0.00500001
    return dict(
        max_abs=p.err,
        storage=all_sizes(p),
        turns=int(total.sum()),
        false=int((~total & ~good).sum()),
        recall=float(good[total].mean()),
        false_alarm=float(1 - good[~total].mean()),
        stable=float(good[:, 7:510][common].mean()),
    )


def physical(s):
    return (
        s["recall"] >= 0.99
        and s["false_alarm"] <= 0.001
        and s["stable"] >= 0.99
        and s["max_abs"] <= 0.00500001
        and s["storage"]["mean"] <= 3072
    )


def identity(p):
    h = hashlib.sha256(json.dumps(p.rows, separators=(",", ":")).encode()).hexdigest()
    return dict(
        pairs=len(p),
        products=len(np.unique(p.product)),
        addresses=h,
        grid=digest(p.grid),
    )


def coverage(p, ids):
    i = np.unique(ids)
    b, n = np.unique(p.block[i], return_counts=True)
    return dict(
        parents=len(i),
        products=len(np.unique(p.product[i])),
        blocks=len(b),
        effective=float(n.sum() ** 2 / (n @ n)),
    )


def enough(c):
    return (
        c["parents"] >= 2000
        and c["products"] >= 30
        and c["blocks"] >= 20
        and c["effective"] >= 16
    )


def natural(p, side):
    # One question takes the actual temporal direction, including in the low-side problem.
    rows = []
    for t in range(0, 224, CFG["transfer_stride"]):
        v = p.grid[:, :, t : t + 512].reshape(-1, 512, 4)
        h = side * v[:, :511, 1 if side == 1 else 2]
        i = h.argmax(1)
        ok = (i >= 8) & (i <= 502) & ((h == h.max(1, keepdims=True)).sum(1) == 1)
        c = v[np.arange(len(i))[:, None], i[:, None].clip(8, 502) + np.arange(1, 5), 3]
        d = c[:, 2:].sum(1) - c[:, :2].sum(1)
        e = v[:, -1, 3] - v[:, 0, 0]
        j = np.flatnonzero(ok & (d != 0) & (e != 0))
        cell = 2 * (d[j] > 0) + (e[j] > 0)
        rows.append(np.column_stack([j // 2, np.full(len(j), t), j % 2, i[j], cell]))
    # Keep repeated market views inside their own parent.
    return np.vstack(rows).astype("i8")


def masking(p, seed):
    r = np.random.default_rng(seed)
    step = CFG["mask_stride"]
    ids = np.repeat(np.arange(len(p)), 224 // step)
    t = np.tile(np.arange(step - 1, 224, step), len(p))
    w = np.tile([4, 8, 16, 32], len(t) // 4)
    return np.column_stack(
        [ids, t, np.full(len(t), 512), w, r.integers(1, 512 // w - 1)]
    ).astype("i8")


def resolution(p, nblocks):
    # Training-only planning proxy. Two fixed global trend approximations with exact local sign.
    estimates = []
    for side in (1, -1):
        table = natural(p, side)
        i, t, j, at, y = table.T
        vals = np.zeros((len(p), 4))
        n = np.zeros_like(vals)
        for start in range(0, len(i), 512):
            a = slice(start, start + 512)
            c = p.grid[i[a, None], j[a, None], t[a, None] + np.arange(512), 3]

            def correct(k):
                return ((c[:, -k:].sum(1) > c[:, :k].sum(1)) == (y[a] % 2)).astype(
                    float
                )

            np.add.at(vals, (i[a], y[a]), correct(16) - correct(64))
            np.add.at(n, (i[a], y[a]), 1)
        x = vals / np.maximum(n, 1)
        by = []
        for b in np.unique(p.block):
            m = (p.block == b)[:, None] & (n > 0)
            if m.sum(0).min() > 0:
                by.append(float(((m * x).sum(0) / m.sum(0)).mean()))
        if len(by) < 16:
            raise ValueError("insufficient planning blocks")
        estimates.append(
            dict(
                blocks=len(by),
                approx_mde=float(3.418 * np.std(by, ddof=1) / np.sqrt(nblocks)),
            )
        )
    return estimates


def prepare(work):
    a, runs = market(work)
    tr = collect(a, runs, "train")
    skip = np.isin(tr.block, np.unique(tr.block)[:24])
    ref = read(ROOT / "configs/addresses.json")
    panels = dict(
        train=tr.sub(np.flatnonzero(~skip)),
        cal=collect(a, runs, "calibration"),
        dev=collect(a, runs, "development"),
    )
    addresses = {}
    evidence = {}
    for key, p in panels.items():
        val = identity(p)
        if val != ref[key]:
            raise ValueError(("market mismatch", key, val))
        ev = evidence[key] = dict(source=val)
        if key == "train":
            for seed in CFG["seeds"]:
                s = plan(seed, len(p))
                assert digest(s) == ref["streams"][str(seed)]["sha"]
                addresses[str(seed)] = s
            continue
        addresses[key + "_mask"] = masking(p, 688 if key == "cal" else 689)
        ev["mask"] = coverage(p, addresses[key + "_mask"][:, 0])
        if key == "dev" and not enough(ev["mask"]):
            raise ValueError(ev)
        for side in (1, -1):
            v = natural(p, side)
            addresses[key + str(side)] = v
            cells = [coverage(p, v[v[:, 4] == c, 0]) for c in range(4)]
            ev[str(side)] = dict(
                total=coverage(p, v[:, 0]), cells=cells, windows=len(v)
            )
            if (key == "dev" and not enough(ev[str(side)]["total"])) or min(
                c["parents"] for c in cells
            ) < (20 if key == "cal" else 100):
                raise ValueError(("coverage", ev))
        for name, far, down in WICK_GROUPS:
            v = find_wicks(p, far, 6000, down)
            assert [len(v), digest(v)] == ref["wick"][key][name]
            assert set(v[:, 4:].ravel()) == {0, 1, 2}
            ev[name] = coverage(p, v[:, 0])
            addresses[key + "_" + name] = v
        print(key, ev, flush=True)
    evidence["resolution"] = resolution(
        tr.sub(np.flatnonzero(skip)), len(np.unique(panels["dev"].block))
    )
    evidence["price"] = accuracy(panels["dev"])
    print("Training-only resolution proxy", evidence["resolution"], flush=True)
    if (
        not physical(evidence["price"])
        or max(r["approx_mde"] for r in evidence["resolution"]) > 0.03
    ):
        raise ValueError(("price or resolution", evidence))
    evidence["addresses"] = {k: digest(v) for k, v in addresses.items()}
    return panels, addresses, evidence
