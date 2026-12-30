"""One bounded training-period audit. Compare choices on disjoint price support."""

from pathlib import Path
import sys
import numpy as np
from base import verify, save, ensure, digest
from panel import windows, layout, decisions, hidden, PAIRS


def average(v, mask):
    n = mask.sum(1)
    return ((v * mask).sum(1) / np.maximum(n, 1))[n > 0]


def bounds(y, block):
    names = list(y)
    _, g = np.unique(block, return_inverse=True)
    count = np.bincount(g)
    total = np.stack([np.bincount(g, weights=y[k]) for k in names], 1)
    rng = np.random.default_rng(21102)
    r = rng.multinomial(len(count), np.full(len(count), 1 / len(count)), size=12000)
    t = 0.025 / 22
    bounds = np.quantile((r @ total) / (r @ count)[:, None], [t, 1 - t], axis=0)
    return dict(
        blocks=len(count),
        effective=float(len(g) ** 2 / (count @ count)),
        means={k: float(y[k].mean()) for k in names},
        ci={k: bounds[:, j].tolist() for j, k in enumerate(names)},
    )


def report(w, vis, hid, sel, close=False, main=False):
    ok = (vis["near"] if close else vis["ok"]) & sel[:, None]
    y = vis["y"]
    keep = ok & (y != 0)
    rows = keep.any(1)
    n = int(keep.sum())
    q = vis["q"]
    out = dict(
        queries=int(sel.sum()),
        with_pairs=int(ok.any(1).sum()),
        legal=int(ok.sum()),
        nonflat=int((vis["live"] & ok).sum()),
        labels=n,
        used=int(rows.sum()),
        also_every_scale=int((vis["fine"] & keep).sum()),
        accepted=False if main else None,
    )
    if not n:
        return out

    def mean(v, mask=keep):
        return float(average(v, mask).mean())

    def selected(r):
        side = np.where(r > 0, PAIRS[0][None, :], PAIRS[1][None, :])
        return np.take_along_axis(vis["ids"], side, axis=1)[keep]

    freq = np.unique(selected(y), return_counts=True)[1]
    out.update(
        products=len(np.unique(w.p[q[rows]])),
        selected_histories=len(freq),
        max_times_chosen=int(freq.max()),
        replication={k: mean((1 + y * pred) / 2) for k, pred in vis["other"].items()},
        sum_agrees=mean((1 + y * vis["total"]) / 2),
        shift_same=mean(y == vis["moved"]),
        shift_opposite=mean(y == -vis["moved"]),
        query_coverage=float(rows.sum() / sel.sum()),
        pair_coverage=float(n / ok.sum()),
    )
    # The centered readout difference from a coin toss is half the signed pair gap.
    comparisons = {"error_above_half": average(y * hid["error"] / 2, keep)}
    for name in ("order", "turns"):
        for k, choice in vis["other"].items():
            comparisons[name + "_" + k] = average((y - choice) * hid[name] / 2, keep)
    ensure(len(comparisons) == 11, "comparison family")
    energy = vis["other"]["energy"]
    out["energy_third_win"] = mean((1 + energy * hid["error"]) / 2)
    out["diagnostics"] = {}
    for name, mask in (
        ("energy_agrees", keep & (energy == y)),
        ("energy_wrong", keep & (energy == -y)),
        ("shift_refuted", keep & (vis["moved"] != y)),
    ):
        if mask.any():
            out["diagnostics"][name] = dict(
                pairs=int(mask.sum()),
                queries=int(mask.any(1).sum()),
                third_win=mean((1 + y * hid["error"]) / 2, mask),
                order_over_random=mean(y * hid["order"] / 2, mask),
                turns_over_random=mean(y * hid["turns"] / 2, mask),
            )
    b = w.end[q[rows]] // (28 * 1440)
    if main:
        out.update(bounds(comparisons, b))
        out["accepted"] = bool(
            out["effective"] >= 16 and min(v[0] for v in out["ci"].values()) > 0
        )
    else:
        out["means"] = {k: float(v.mean()) for k, v in comparisons.items()}
    return out


def summary(w):
    orders = layout()
    v = decisions(w, orders)
    # Freeze identities and visible decisions before reading held segment for scoring.
    key = digest({k: v[k].tolist() for k in ("q", "ids", "ok", "complex", "y")})
    mid = hidden(w.a[:, 172:340], orders, v["q"], v["ids"])
    main = np.arange(len(v["q"])) < w.n
    panels = {}
    for name, idx in [("main", main), ("reserved", ~main)]:
        for label, shape in [("all", True), ("complex", v["complex"])]:
            for scope, close in [("all_pairs", False), ("closest", True)]:
                panels["/".join((name, label, scope))] = report(
                    w, v, mid, idx & shape, close, main=(name == "main" and not close)
                )
    return dict(
        addresses=w.identity,
        visible_key=key,
        library=w.m,
        main=w.n,
        reserved=len(main) - w.n,
        dropped=w.dropped,
        layout=orders,
        panels=panels,
        passed=all(
            panels["main/" + s + "/all_pairs"]["accepted"] for s in ("all", "complex")
        ),
    )


if __name__ == "__main__":
    release = verify()
    r = summary(windows(Path(sys.argv[1])))
    save(Path(sys.argv[2]), dict(release=release, **r))
