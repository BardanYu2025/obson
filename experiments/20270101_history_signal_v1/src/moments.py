"""Fixed OHLC moments and first variations. No network or forecasts."""

from dataclasses import dataclass


from pathlib import Path
import sys
import numpy as np
from base import ROOT, digest, ensure, read, save, sha
from frames import CUT, forbidden, parent_runs


COUNTS = {"later": 9901, "other": 2159}


def collect(tape, pack):
    a, groups, held = parent_runs(tape)
    intervals = forbidden(pack)
    panels = {key: [] for key in ("early", "later", "other")}
    for (p, c), by in sorted(groups.items()):
        for start, end in by[1]:
            for i in range(start, end - 511, 512):
                u = a[i : i + 512]
                left, right = u[0, 0], u[-1, 0]
                if any(left < r and right >= low for low, r in intervals[c]):
                    continue
                if left >= CUT:
                    key = "other" if p in held else "later"
                elif right < CUT and p not in held:
                    key = "early"
                else:
                    continue
                o, h, low, cl = u[:, 1:].T
                ensure(
                    (np.diff(u[:, 0]) > 0).all()
                    and (low > 0).all()
                    and (np.maximum(o, cl) <= h).all()
                    and (np.minimum(o, cl) >= low).all(),
                    "physical bars",
                )
                panels[key].append((p, c, i, u))
    for k, n in COUNTS.items():
        ensure(len(panels[k]) == n, k)
    return panels


SPAN = 28 * 1440
SWAPS = {}
for name, step in (("eight", 8), ("one", 1)):
    index = np.arange(32)
    if step == 1:
        index[8:24] ^= 1
    if step == 8:
        index[8:24] = np.r_[16:24, 8:16]
    SWAPS[name] = np.arange(128).reshape(32, 4)[index].ravel()


def cut(a):
    # One price-blind cut per parent. No gap, no block boundary.
    t = a[:, 0]
    valid = (t[71:] - t[:-71] == 71) & (t[71:] // SPAN == t[:-71] // SPAN)
    idx = np.flatnonzero(valid)
    if not len(idx):
        return None
    j = idx[np.argmin(np.abs(idx - 220))]
    return a[j : j + 72]


def dates(year):
    return int(np.datetime64(f"{year}-01-01", "m").astype(int))


def parts(panels):
    groups = dict(
        ref=[],
        fit_g=[],
        source=[],
        fit_e=[],
        later=panels["later"],
        other=panels["other"],
    )
    margins = 0
    for r in panels["early"]:
        lo, hi = r[-1][[0, -1], 0]
        for key, lo_year, h in (
            ("ref", 2016, 2018),
            ("fit_g", 2018, 2019),
            ("source", 2019, 2020),
            ("fit_e", 2020, 2021),
        ):
            if dates(lo_year) <= lo <= hi < dates(h):
                groups[key].append(r)
                break
        else:
            margins += 1
    ensure(
        sum(map(len, groups.values())) + margins == sum(map(len, panels.values())),
        "split",
    )
    return groups, margins


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-14)


def centered(x, group):
    out = x.copy()
    for g in np.unique(group):
        m = group == g
        out[m] -= x[m].mean(0)
    return out


def price(q):
    return (1e4 * np.log(q / q[:, 0:1, 0:1])).reshape(len(q), -1)


def controls(x, t):
    # All columns refer only to the visible side. Used solely to remove explanations.
    v = price(x).reshape(-1, 32, 4)
    o, h, low, c = v.transpose(2, 0, 1)
    gaps = np.abs(o[:, 1:] - c[:, :-1])
    raw = np.diff(np.sort(x.reshape(len(x), -1), axis=1))
    tick = np.where(raw > 0, raw, np.iinfo(np.int64).max).min(1)
    tick = np.where(tick == np.iinfo(np.int64).max, 0, tick)
    clock = np.eye(24)[(t // 60) % 24]
    activity = np.column_stack(
        [
            h.mean(1) - low.mean(1),
            gaps.mean(1),
            np.abs(c - o).mean(1),
            h.max(1) - low.min(1),
            (h[:, :8] - low[:, :8]).mean(1),
            (h[:, -8:] - low[:, -8:]).mean(1),
            np.abs(c[:, -1]),
            1e4 * tick / x[:, 0, 0],
        ]
    )
    w = np.log1p(activity.clip(min=0))
    return np.column_stack(
        [
            clock,
            np.log(x[:, 0, 0]),
            w,
            w * w,
            (h == low).mean(1),
            (o == c).mean(1),
            np.sign(c[:, -1]),
        ]
    )


@dataclass
class Panel:
    x: np.ndarray
    y: np.ndarray
    b: np.ndarray
    group: np.ndarray
    product: np.ndarray
    block: np.ndarray
    meta: dict


def build(rows):
    selected = [(p, c, i, a) for p, c, i, raw in rows if (a := cut(raw)) is not None]
    q = np.stack([r[3] for r in selected])
    t = q[:, 40, 0]
    product = np.array([r[0] for r in selected])
    block = t // SPAN
    _, group, counts = np.unique(
        np.array([f"{p}/{b}" for p, b in zip(product, block)]),
        return_inverse=True,
        return_counts=True,
    )
    keep = counts[group] > 1
    meta = dict(
        parent=len(rows),
        continuous=len(q),
        n=int(keep.sum()),
        products=int(len(np.unique(product[keep]))),
        blocks=int(len(np.unique(block[keep]))),
        addresses=digest(
            [[p, c, i, int(a[0, 0])] for (p, c, i, a), ok in zip(selected, keep) if ok]
        ),
    )
    q = q[keep]
    x = q[:, 40:, 1:]
    y = q[:, :32, 1:]
    ensure(len(q) > 0 and (np.diff(q[:, :, 0], axis=1) == 1).all(), "no breaks")
    return Panel(
        unit(price(x)),
        price(y),
        controls(x, t[keep]),
        group[keep],
        product[keep],
        block[keep],
        meta,
    )


def pinv(x):
    return np.linalg.pinv(x, rcond=1e-9)


class Adjust:
    """One fixed linear transformation for all observables on an environment."""

    def __init__(self, p, mode, fit=None):
        self.p, self.mode, self.fit = p, mode, fit
        self.b = centered(p.b, p.group)
        if mode == "past":
            self.inv = pinv(centered(fit.b, fit.group))
        if mode == "block":
            self.blocks = []
            for k in np.unique(p.block):
                ids = np.flatnonzero(p.block == k)
                m = self.b[ids]
                u, scale, _ = np.linalg.svd(m, full_matrices=False)
                self.blocks.append((ids, u[:, scale > max(1.0, scale[0]) * 1e-9]))

    def apply(self, x, old=None):
        y = centered(x, self.p.group)
        if self.mode == "past":
            y -= self.b @ (self.inv @ centered(old, self.fit.group))
        if self.mode == "block":
            for ids, u in self.blocks:
                y[ids] -= u @ (u.T @ y[ids])
            y = centered(y, self.p.group)
        return y

    def transpose(self, y):
        if self.mode == "past":
            return centered(y, self.p.group), -centered(
                self.inv.T @ (self.b.T @ y), self.fit.group
            )
        return self.apply(y), None


def distance(a, b, an, bn):
    return np.sqrt(np.maximum((an[:, None] + bn[None, :]) - 2 * (a @ b.T), 0))


def signals(r, p):
    # Rows are the query vectors that come from a frozen early cross moment.
    rv = Adjust(r, "block").apply(r.x) / len(r.x)
    ensure(np.linalg.norm(rv.sum(0)) < 1e-9, "constant term")
    rn = (r.y * r.y).sum(1)
    views = {k: np.empty_like(p.x) for k in ["full", *SWAPS]}
    for start in range(0, len(p.x), 256):
        s = slice(start, start + 256)
        y = p.y[s]
        yn = (y * y).sum(1)
        d = distance(y, r.y, yn, rn)
        # Energy kernel = (||y||+||r||-d)/2. Additive terms vanish after centering.
        views["full"][s] = (-0.5 * d) @ rv
        for name, index in SWAPS.items():
            d2 = distance(y[:, index], r.y, yn, rn)
            views[name][s] = (0.25 * (d2 - d)) @ feature(rv, name)
    return views


def feature(v, name):
    if name == "full":
        return v
    return 0.5 * (v - v[:, SWAPS[name]])


def tangent(v, m):
    d = v @ m.T
    return d - v * (v * d).sum(1, keepdims=True)


def signal_gradient(v, g):
    return (g - v * (v * g).sum(1, keepdims=True)).T @ v


def gradient(a, t, name):
    # Exact derivative of the finite sample statistic, scaling and controls fixed.
    g, pg = a.transpose(t / len(t))

    def part(v, z):
        if name == "full":
            return signal_gradient(v, z)
        return 0.5 * (signal_gradient(v, z) - signal_gradient(v[:, SWAPS[name]], z))

    m = part(a.p.x, g)
    if pg is not None:
        m += part(a.fit.x, pg)
    return 0.5 * (m + m.T)


def movement(v, name, m):
    if name == "full":
        return tangent(v, m)
    return 0.5 * (tangent(v, m) - tangent(v[:, SWAPS[name]], m))


def summarize(values, p, d=None, t=None):
    z = dict(mean=float(values.mean()))
    for col, key in [(p.block, "block"), (p.product, "product")]:
        sums = np.bincount(np.unique(col, return_inverse=True)[1], weights=values)
        n = np.unique(col, return_counts=True)[1]
        z[key] = dict(
            n=len(n),
            plus=int((sums > 0).sum()),
            drop=float(((sums.sum() - sums) / (n.sum() - n)).min()),
            effective=float(n.sum() ** 2 / (n @ n)),
        )
        if key == "block":
            z["calendar"] = [
                [int(b), int(c), float(v)] for b, c, v in zip(np.unique(col), n, sums)
            ]
    if d is not None:
        rnd = np.random.default_rng(1103)
        # Hold residuals fixed. Shuffle within product x time block only.
        order = np.argsort(p.group, kind="stable")
        _, sizes = np.unique(p.group, return_counts=True)
        begins = np.repeat(np.cumsum(sizes) - sizes, sizes)
        ix = np.arange(len(order)) - begins
        ranked = t[order]
        r = sorted(
            float(
                np.einsum(
                    "ij,ij->",
                    d[order],
                    ranked[
                        begins
                        + (ix + np.repeat(rnd.integers(1, sizes), sizes))
                        % np.repeat(sizes, sizes)
                    ],
                )
                / len(order)
            )
            for _ in range(127)
        )
        z.update(shifts=dict(median=r[63], p95=r[120], best=r[-1]))
    return z


def probe(p, fit, ts, prev, mode, move=None):
    a = Adjust(p, mode, fit)

    def act(f):
        return a.apply(f(p.x), f(fit.x) if mode == "past" else None)

    out = {}
    directions = {}
    for key in ts:
        t = a.apply(ts[key], prev[key] if mode == "past" else None)
        u = act(lambda v: feature(v, key))
        g = gradient(a, t, key)
        norm = np.linalg.norm(g)
        ensure(np.isfinite(norm) and norm > 0, "gradient")
        directions[key] = g / norm
        out[key] = dict(
            base=summarize((u * t).sum(1), p),
            norm=float(norm),
            rms=float(np.sqrt((t * t).sum() / len(t))),
        )
        for target in ["full", key] if key != "full" else ["full"]:
            m = (directions if move is None else move)[target]
            d = act(lambda v: movement(v, key, m))
            val = (d * t).sum(1)
            ensure(
                np.isclose(val.mean(), (m * g).sum(), rtol=1e-7, atol=1e-12),
                "derivative",
            )
            out[key]["via_" + target] = dict(
                **summarize(val, p, d, t), cos=float((g * m).sum() / norm)
            )
    return out, directions


def screen(entry):
    rows = np.array(entry["calendar"])
    idx = np.random.default_rng(117).integers(0, len(rows), size=(4096, len(rows)))
    draws = rows[idx, 2].sum(1) / rows[idx, 1].sum(1)
    left, right = np.quantile(draws, [0.025, 0.975])
    entry["band"] = [float(left), float(right)]
    entry["supported"] = bool(
        rows[:, 1].sum() >= 500
        and entry["block"]["effective"] >= 16
        and entry["product"]["n"] >= 4
    )
    entry["pass"] = bool(
        entry["supported"]
        and left > 0
        and entry["mean"] > max(0.0, entry["shifts"]["p95"])
        and all(
            entry[col]["plus"] * 2 > entry[col]["n"] and entry[col]["drop"] > 0
            for col in ["product", "block"]
        )
    )


def study(panels):
    groups, margin = parts(panels)
    times = [(dates(y), dates(y + 1)) for y in [2018, 2019, 2020]]
    late = (dates(2021), int(np.datetime64("2022-10-01", "m").astype(int)))
    spans = [(dates(2016), dates(2018)), *times, late, late]
    ps = {}
    for (key, rows), (a, b) in zip(groups.items(), spans, strict=True):
        keep = [
            r
            for r in rows
            if (r[-1][0, 0] // SPAN) * SPAN >= a
            and (1 + r[-1][-1, 0] // SPAN) * SPAN <= b
        ]
        ps[key] = build(keep)
        ps[key].meta["before_edge_cut"] = len(rows)
    for p in ("source", "later", "other"):
        ensure(len(ps[p].x) > 1, "coverage")
    for key, p in ps.items():
        print(key, p.meta, flush=True)
    ensure(set(ps["ref"].product).isdisjoint(ps["other"].product), "transfer")
    for key in ps:
        ensure(
            np.unique(ps[key].block).size >= 2 and np.unique(ps[key].product).size >= 2,
            "insufficient coverage",
        )

    t = {k: signals(ps["ref"], p) for k, p in ps.items() if k != "ref"}
    report = dict(meta={k: p.meta for k, p in ps.items()}, margin=margin, results={})
    for mode in ("center", "block", "past"):
        start, direction = probe(
            ps["source"], ps["fit_g"], t["source"], t["fit_g"], mode
        )
        rows = dict(source=start)
        for k in ("later", "other"):
            rows[k] = probe(ps[k], ps["fit_e"], t[k], t["fit_e"], mode, direction)[0]
            for items in rows[k].values():
                for name, entry in items.items():
                    if name.startswith("via_"):
                        screen(entry)
        report["results"][mode] = rows
    support = all(
        p.meta["n"] >= 500 and p.meta["products"] >= 4 and p.meta["blocks"] >= 8
        for k, p in ps.items()
        if k not in ("later", "other")
    )
    checks = {}
    for key in ["full", *SWAPS]:
        checks[key] = {}
        for route in sorted({"via_full", "via_" + key}):
            cells = [
                report["results"][m][k][key][route]
                for m in ("block", "past")
                for k in ("later", "other")
            ]
            checks[key][route] = dict(
                supported=support and all(c["supported"] for c in cells),
                hits=sum(c["pass"] for c in cells),
                eligible=support and all(c["pass"] for c in cells),
            )
    report["criteria"] = checks
    report["joint"] = all(row["via_full"]["eligible"] for row in checks.values())
    return report


def main(tape, pack, out):
    ensure(not out.exists(), "output exists")
    rel = ROOT / "release.json"
    for f, h in read(rel)["files"].items():
        ensure(sha(ROOT / f) == h, f)
    panels = collect(tape, pack)
    ids = {k: digest([[p, c, i] for p, c, i, v in rows]) for k, rows in panels.items()}
    ensure(ids == read(ROOT / "configs/addresses.json"), "address mismatch")
    result = dict(release=sha(rel), addresses=ids, **study(panels))
    save(out, result)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
