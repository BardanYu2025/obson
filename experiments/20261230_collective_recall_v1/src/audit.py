"""Audit of a proposed learning signal using archived cosines, never a network."""

import sys
from pathlib import Path
import numpy as np
from base import verify, read, save, sha, ensure, quiet, ROOT
from window import windows
from paired import pairs, decide
from recall import observations, witness, original, response, descent, win, rowdot

FAMILY = 28


def bands(groups, contrasts):
    _, g, n = np.unique(groups, return_inverse=True, return_counts=True)
    eff = float(len(groups) ** 2 / (n @ n))
    s = np.column_stack([np.bincount(g, weights=v) for v in contrasts.values()])
    rng = np.random.default_rng(21301)
    w = rng.multinomial(len(n), np.ones(len(n)) / len(n), size=12000)
    t = 0.025 / FAMILY
    lo, hi = np.quantile((w @ s) / (w @ n)[:, None], [t, 1 - t], axis=0)
    return dict(
        n=len(g),
        blocks=len(n),
        effective=eff,
        effects={
            k: dict(
                delta=float(v.mean()),
                lo=float(a),
                hi=float(b),
                up=bool(eff >= 16 and a > 0),
            )
            for (k, v), a, b in zip(contrasts.items(), lo, hi, strict=True)
        },
    )


def npfile(p):
    with np.load(p, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def check(folder, manifest):
    for key, r in manifest.items():
        f = folder / key
        ensure(f.stat().st_size == r["bytes"] and sha(f) == r["sha256"], key)


def old_blind(data, y):
    rows = read(data / "key.json")["deck"]
    ans = read(data / "answers.json")
    parts = [(r, v) for r, v in zip(rows, ans, strict=True) if r["repeat"] == -1]
    ensure(len(parts) == 108, "sealed")
    q = np.array([r["q"] for r, v in parts]) + 23004
    h = np.array([[r["l"], r["r"]] for r, v in parts])
    signs = np.array([dict(L=1, R=-1).get(v[0], 0) for r, v in parts])
    result = {}
    for key, v in y.items():
        g = descent(v[q], v[h], np.ones_like(h, dtype=float) * 0.5)[0]
        pred = decide(g[:, 0] - g[:, 1])
        result[key] = dict(
            agree=int((signs * pred > 0).sum()),
            disagree=int((signs * pred < 0).sum()),
            unsure=int((signs * pred == 0).sum()),
        )
    return result


def panel(market, folder):
    spec = read(ROOT / "configs/archive.json")
    check(folder, spec["files"])
    tape = np.memmap(market / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    idx = npfile(folder / "addresses.npz")
    offsets = idx["offsets"]
    q = np.arange(23004, len(offsets))
    ensure(len(q) == 12093 and (np.diff(np.sort(offsets)) >= 512).all(), "old offsets")
    ensure(
        tape[offsets[:23004] + 511, 0].max() < tape[offsets[q], 0].min(), "historical"
    )
    a = tape[offsets[:, None] + np.arange(512), 1:]
    ensure((a > 0).all(), "price")
    check0 = npfile(folder / "checks.npz")
    np.testing.assert_array_equal(check0["complex"], quiet(a[q]))
    return idx, a, q, check0


def records(a):
    ys = []
    comparison = [[], [], []]
    facts = {}
    for i in range(0, len(a), 512):
        b = a[i : i + 512]
        y, controls = observations(b)
        ys.append(y)
        for p, v in zip(comparison, controls, strict=True):
            p.append(v)
        for k, v in (witness(b[:, 1::2, ::3]) | original(b)).items():
            facts.setdefault(k, []).append(v)
    return (
        np.vstack(ys),
        [np.vstack(p) for p in comparison],
        {k: np.vstack(v) for k, v in facts.items()},
    )


def weighted_value(x, q, h):
    return 100 * np.einsum("ij,ikj->ik", x[q], x[h])


def stages(folder, idx, q, y, ctl, facts, check0, method):
    rank = npfile(folder / method / "rank.npz")
    h = rank["top"]
    sim = rank["cos"]
    ensure(h.shape == sim.shape == (len(q), 5) and np.isfinite(sim).all(), "ranks")
    ensure(
        (np.diff(sim) <= 0).all() and (np.diff(np.sort(h)) > 0).all(), "distinct ranks"
    )
    ensure(
        ((h >= 0) & (h < 23004)).all()
        and (idx["products"][h] != idx["products"][q, None]).all(),
        "eligible",
    )
    p, g, err = response(y, ctl, h, q, sim)
    rng = np.random.default_rng(21304)
    # Under the same eligibility, exchange query notes but keep query-specific p.
    m = idx["products"][q]
    block = idx["blocks"]
    key = np.column_stack([np.unique(m, return_inverse=True)[1], block])
    _, nodes = np.unique(key, axis=0, return_inverse=True)
    perm = np.arange(len(q))
    for v in np.unique(nodes):
        a = rng.permutation(np.flatnonzero(nodes == v))
        perm[a] = np.roll(a, 1)
    swap = []
    for i in range(0, len(q), 128):
        r = slice(i, i + 128)
        swap.append(descent(y[q[perm[r]]], y[h[r]], p[r])[0])
    g["swap"] = np.vstack(swap)
    # Strong fixed analytical comparison. No votes, no conditioning on the other histories.
    g["dot"] = np.concatenate(
        [
            np.einsum("ij,ikj->ik", y[q[i : i + 128]], y[h[i : i + 128]])
            for i in range(0, len(q), 128)
        ]
    )
    w = {
        **{k: win(v) for k, v in g.items()},
        "current": np.eye(5)[np.zeros(len(q), int)],
        "uniform": np.full_like(p, 0.2),
    }
    ties = (w["live"] > 0).sum(1) > 1
    values = {k: weighted_value(v, q, h) for k, v in facts.items()}
    # The archive stores three scale scores with no 100 factor.
    np.testing.assert_allclose(
        values["legacy"], 100 * check0[method + "_order"].mean(2), atol=1e-10
    )
    subsets = {}
    for label, sel in [("all", np.ones(len(q), bool)), ("complex", check0["complex"])]:
        use = np.nonzero(sel)[0]
        desc = dict(
            ties=int(ties[sel].sum()),
            loss=float(err[sel].mean()),
            swapped_self=int((perm[sel] == use).sum()),
        )
        desc["overlap"] = {
            k: float(rowdot(w["live"][sel], v[sel]).mean()) for k, v in w.items()
        }
        desc["counts"] = {}
        for key in ("live", "current"):
            c = np.bincount(
                h[sel].ravel(), weights=w[key][sel].ravel(), minlength=23004
            )
            exposure = np.bincount(h[sel].ravel(), minlength=23004)
            desc["counts"][key] = dict(
                appeared=int((exposure > 0).sum()),
                unique=int((c > 0).sum()),
                effective=float(len(use) ** 2 / (c @ c)),
                largest=float(c.max()),
                max_appearances=int(exposure.max()),
                share_top_decile_of_appeared=float(
                    np.sort(c)[-max(1, int(np.count_nonzero(exposure) * 0.1)) :].sum()
                    / len(use)
                ),
                selection_rate_ge10=float(
                    np.max(c[exposure >= 10] / exposure[exposure >= 10])
                )
                if (exposure >= 10).any()
                else None,
            )
        contrasts = {}
        for key, v in values.items():
            picks = {k: rowdot(u, v)[sel] for k, u in w.items()}
            d = p * (v - rowdot(v, p)[:, None])
            grad = rowdot(d, g["live"])[sel]
            desc[key] = {k: float(t.mean()) for k, t in picks.items()}
            desc[key]["gradient"] = float(grad.mean())
            desc[key]["gradient_positive"] = float((grad > 0).mean())
            if key == "order":
                for k in ["current", "ignore", "swap", "level"]:
                    contrasts[key + "_" + k] = picks["live"] - picks[k]
                contrasts["order_gradient"] = grad
            if key == "background":
                contrasts["background_current"] = picks["live"] - picks["current"]
        subsets[label] = dict(**desc, **bands(block[sel], contrasts))
    return subsets


def run(market, folder):
    mark = verify()
    w = windows(market)
    pair, ds = pairs(w)
    pair["queries"] = {
        "same_group": w.n,
        "reserved": len(w.a) - w.m - w.n,
        "library": w.m,
        "identity": w.identity,
    }
    for k, (t, d) in ds.items():
        pair[k] = bands(t, d)
    del w
    print("Matched, two-candidate checks complete", flush=True)
    idx, a, q, check0 = panel(market, folder)
    y, ctl, stats = records(a)
    ensure(y.shape == (35097, sum(257 - 2 * (2**k) for k in range(7))), "notes")
    del a
    archived = {}
    for method in ("873-A", "874-A", "price"):
        archived[method] = stages(folder, idx, q, y, ctl, stats, check0, method)
        print("Recorded", method, flush=True)
    items = [b["effects"] for m in ("873-A", "874-A") for b in archived[m].values()]
    count = sum(map(len, items)) + sum(len(pair[k]["effects"]) for k in ds)
    ensure(count == FAMILY, "contrasts")

    def all_pass(key):
        return all(d[key]["up"] for d in items)

    return dict(
        release=mark,
        paired=pair,
        archived=archived,
        blind=old_blind(folder, dict(recall=y, levels=ctl[0])),
        checks=dict(
            order=all(
                all_pass("order_" + k)
                for k in ("current", "ignore", "swap", "level", "gradient")
            ),
            background=all_pass("background_current"),
            switch_keep=all(d["up"] for k in ds for d in pair[k]["effects"].values()),
        ),
    )


if __name__ == "__main__":
    ensure(
        len(sys.argv) == 4, "market directory, prior review directory, new result file"
    )
    save(Path(sys.argv[3]), run(Path(sys.argv[1]), Path(sys.argv[2])))
