"""Within-training arithmetic only. No fitting and no torch imports."""

import os
from pathlib import Path
import numpy as np
from .identity import ROOT, sha, read, verify, emit, CFG


def addresses():
    folder = Path(os.environ["BABEL_CACHE"])
    source = read(ROOT / "configs/binding.json")
    for name, h in source["cache"].items():
        if sha(folder / name) != h:
            raise ValueError(name)
    cat = read(folder / "catalog.json")
    assert (cat["inputs"], cat["design"]) == (
        source["inputs_hash"],
        source["design_hash"],
    )
    bars = np.memmap(
        folder / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    windows = [
        (p, j)
        for p, contract, period, split, start, count in cat["runs"]
        if period == 1 and split == "train"
        for j in range(start, start + count - 511, 512)
    ]
    assert len(windows) == CFG["windows"] == len({j for _, j in windows})
    return bars, windows


def profile(x):
    # C[-2] and C[+2] are the nearest observable closes. No hidden bar enters the keys.
    d = np.diff(x, axis=1)
    a, b, c, e = (d[:, k : k + 12] for k in (0, 12, 40, 52))
    remote = sum(np.abs(y).sum(1) for y in (a, b, c, e))
    inner = np.abs(b).sum(1) + np.abs(c).sum(1)
    net = b.sum(1) + a.sum(1) - c.sum(1) - e.sum(1)
    steer = 2 * (b.sum(1) - c.sum(1)) - net
    near = np.abs(d[:, 24:30]).sum(1) + np.abs(d[:, 34:40]).sum(1)
    center = np.sign(2 * x[:, 32] - x[:, 30] - x[:, 34]) + 1
    active = (d[:, 31] != 0).astype(np.int64)
    turn = (np.sign(d[:, 31]) * np.sign(d[:, 32]) < 0).astype(np.int64)
    return np.column_stack(
        (
            d[:, 29],
            x[:, 34] - x[:, 30],
            d[:, 34],
            near,
            remote,
            net,
            np.sign(steer),
            np.sign(2 * inner - remote),
            center,
            active,
            turn,
        )
    )


def collect(bars, windows):
    products = sorted({p for p, j in windows})
    pi = {p: i for i, p in enumerate(products)}
    out = []
    for k in range(0, len(windows), 192):
        part = windows[k : k + 192]
        idx = np.array([j for _, j in part])[:, None] + np.arange(512)
        t = bars["m"][idx]
        assert (np.diff(t, axis=1) > 0).all()
        assert np.all(t < np.datetime64("2022-10-01", "m").astype(int))
        raw = bars["x"][idx, 3]
        assert np.isfinite(raw).all() and (raw > 0).all()
        # Native-price integer arithmetic only within a product, never mix levels across products.
        value = np.rint(raw * 1e6).astype(np.int64)
        assert np.max(np.abs(raw * 1e6 - value)) < 0.01
        assert np.all((np.diff(value, axis=1) == 0) == (np.diff(raw, axis=1) == 0))
        lo = np.arange(0, 512 - 64, 8)
        rr, cc = np.nonzero((t[:, lo + 64] - t[:, lo]) == 64)
        j = lo[cc]
        times = t[rr, j + 32]
        quarter = times.astype("datetime64[m]").astype("datetime64[M]").astype(int) // 3
        minute = times % 1440
        session = np.where(
            (minute >= 1200) | (minute < 240), 0, np.where(minute < 720, 1, 2)
        )
        pid = np.array([pi[p] for p, _ in part])[rr]
        x = value[rr[:, None], j[:, None] + np.arange(65)]
        out.append(np.column_stack((pid, quarter, session, cc % 9 == 0, profile(x))))
    return np.concatenate(out), products


def compare(data, signal, strict):
    # product, quarter, session, immediate left increment, end gap, immediate right,
    # absolute changes locally and far; optionally net approach on the two outer flanks.
    key = [0, 1, 2, 4, 5, 6, 7, 8] + ([9] if strict else [])
    keep = data[:, signal] != 0
    tab = data[keep]
    if not len(tab):
        return dict(supported=False)
    order = np.lexsort(tuple(tab[:, j] for j in key[::-1]))
    tab = tab[order]
    change = np.zeros(len(tab) - 1, dtype=bool)
    for j in key:
        change |= tab[1:, j] != tab[:-1, j]
    starts = np.r_[0, 1 + np.flatnonzero(change)]
    pos = tab[:, signal] > 0
    n = np.diff(np.r_[starts, len(tab)])
    a = np.add.reduceat(pos.astype(np.int64), starts)
    b = n - a
    same = (a > 0) & (b > 0)
    if not same.any():
        return dict(supported=False)

    def sum_groups(x):
        return np.add.reduceat(x, starts)[same]

    ids = tab[starts[same]]
    a, b = a[same], b[same]
    weight = a * b / (a + b)
    quarter, pid = ids[:, 1], ids[:, 0]

    def eff(w):
        return float(w.sum() ** 2 / (w @ w))

    wq = np.bincount(quarter, weights=weight)
    wp = np.bincount(pid, weights=weight)
    ret = dict(
        eligible_inputs=len(data),
        nonzero_inputs=len(tab),
        matched=int((a + b).sum()),
        cells=len(a),
        products=int((wp > 0).sum()),
        quarters=int((wq > 0).sum()),
        effective_quarters=eff(wq),
        supported=bool(
            (a + b).sum() >= 2000 and (wp > 0).sum() >= 16 and eff(wq) >= 16
        ),
    )
    for name, j in [("above", 12), ("active", 13), ("turn", 14)]:
        y = tab[:, j].astype(float) / (2 if j == 12 else 1)
        hi = sum_groups(pos * y) / a
        low = sum_groups((~pos) * y) / b
        effect = hi - low

        def by(key):
            w = np.bincount(key, weights=weight)
            v = np.bincount(key, weights=weight * effect)
            return v[w > 0] / w[w > 0]

        q = by(quarter)
        p = by(pid)
        ret[name] = dict(
            delta=float(np.average(effect, weights=weight)),
            hi=float(np.average(hi, weights=weight)),
            low=float(np.average(low, weights=weight)),
            positive_quarters=int((q > 0).sum()),
            positive_products=int((p > 0).sum()),
            quarter_mean=float(q.mean()),
            product_mean=float(p.mean()),
            quarter_effects=q.tolist(),
        )
    return ret


def main():
    rev = verify()
    bars, windows = addresses()
    data, names = collect(bars, windows)
    measures = {}
    for stride, tab in [(8, data), (72, data[data[:, 3] == 1])]:
        for signal, col in [("direction", 10), ("activity", 11)]:
            for exact in [False, True]:
                key = f"{stride}-{signal}-" + ("strict" if exact else "core")
                m = compare(tab, col, exact)
                print(key, m.get("matched"), m.get("effective_quarters"), flush=True)
                measures[key] = m

    def consistent(name, outcome):
        for stride in (8, 72):
            for kind in ("core", "strict"):
                m = measures[f"{stride}-{name}-{kind}"]
                if not m["supported"]:
                    return False
                stat = m[outcome]
                if (
                    min(stat["delta"], stat["quarter_mean"], stat["product_mean"])
                    < 0.01
                    or stat["positive_quarters"] * 3 < 2 * m["quarters"]
                ):
                    return False
        return True

    emit(
        "market.json",
        dict(
            commit=rev,
            windows=len(windows),
            products=names,
            total=len(windows) * 56,
            continuous=len(data),
            nonoverlap=int(data[:, 3].sum()),
            measures=measures,
            signals={
                key: consistent(key, task)
                for key, task in [("direction", "above"), ("activity", "active")]
            },
        ),
    )


if __name__ == "__main__":
    main()
