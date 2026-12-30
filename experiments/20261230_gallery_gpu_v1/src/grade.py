"""Only retrospective scoring has access to direction and complex strata."""

import numpy as np
from .identity import CFG, ROOT, read
from .address import SCOPE, quotes

WIDTHS = (8, 32, 128)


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


def describe(x):
    assert x.shape[1:] == (512, 4) and np.all(x > 0)
    parts = []
    for w in WIDTHS:
        d = np.sign(x[:, w - 1 :: w, 3] - x[:, ::w, 0])
        parts.append((d - d.mean(1, keepdims=True)) / np.sqrt(2 * d.shape[1]))
    return parts, quiet(x)


def comparisons():
    return [(arm, other) for arm in CFG["arms"] for other in (arm + "-init", "price")]


def labels(tape, idx):
    out = [np.empty((len(idx.offsets), 512 // w), dtype="f8") for w in WIDTHS]
    calm = np.empty(len(idx.offsets), dtype=bool)
    for i in range(0, len(calm), 256):
        s = slice(i, i + 256)
        parts, calm[s] = describe(quotes(tape, idx.offsets[s]))
        for v, d in zip(out, parts, strict=True):
            v[s] = d
    return out, calm[idx.m :]


def matches(parts, m, ids):
    return np.stack([np.einsum("ij,ikj->ik", v[m:], v[ids]) for v in parts], axis=-1)


def bootstrap(g):
    b = np.bincount(g)
    r = np.random.default_rng(CFG["bootstrap"]).multinomial(
        len(b), np.full(len(b), 1 / len(b)), CFG["draws"]
    )
    return b, r / (r @ b)[:, None]


def balance(a, x):
    g = np.unique(a, return_inverse=True)[1]
    return float(np.mean(np.bincount(g, weights=x) / np.bincount(g)))


def panel(idx, data, sel):
    _, g = np.unique(idx.blocks[sel], return_inverse=True)
    b, f = bootstrap(g)
    eff = float(len(sel) ** 2 / (b @ b))
    assert len(b) >= 2
    products = idx.products[idx.m :][sel]
    contracts = idx.contracts[idx.m :][sel]

    def compare(a, c):
        x, y = data[a], data[c]
        d = x["order"][sel, 0] - y["order"][sel, 0]
        gain = d.mean(1)
        block = np.bincount(g, weights=gain)
        tail = 0.025 / (len(comparisons()) * 2)
        lo, hi = np.quantile(f @ block, [tail, 1 - tail])
        change = x["top"][sel, 0] != y["top"][sel, 0]
        safe = (x["margin"][sel] > 2 * CFG["old_error"]) & (
            y["margin"][sel] > 2 * CFG["old_error"]
        )
        sub = [
            ((block.sum() - block) / (len(sel) - b)).min(),
            (block / b).mean(),
            balance(products, gain),
            balance(contracts, gain),
        ]
        limit = CFG["minimum_gain"]
        passes = (
            eff >= CFG["minimum_blocks"]
            and gain.mean() >= limit
            and lo > 0
            and min(sub) > 0
            and d.mean(0).min() > 0
        )
        return dict(
            delta=float(gain.mean()),
            interval=[float(lo), float(hi)],
            scale=d.mean(0).tolist(),
            omit_min=float(sub[0]),
            time=float(sub[1]),
            product=sub[2],
            contract=sub[3],
            changed=int(change.sum()),
            on_change=float(gain[change].mean()) if change.any() else None,
            top5_delta=float(x["order"][sel].mean() - y["order"][sel].mean()),
            well_separated=int(safe.sum()),
            well_separated_delta=float(gain[safe].mean()) if safe.any() else None,
            outcome="pass"
            if passes
            else (
                "low_support"
                if eff < CFG["minimum_blocks"]
                else "lower"
                if hi < 0
                else "below_target"
                if hi < limit
                else "uncertain"
            ),
        )

    return dict(
        queries=len(sel),
        effective=eff,
        blocks=len(b),
        products=len(np.unique(products)),
        contracts=len(np.unique(contracts)),
        methods={
            k: dict(
                order=float(x["order"][sel, 0].mean()),
                scales=x["order"][sel, 0].mean(0).tolist(),
                top5=float(x["order"][sel].mean()),
                old8=float(x["old_order"][sel].mean()),
                ties=int((x["margin"][sel] <= 1e-12).sum()),
                near=int((x["margin"][sel] <= 2 * CFG["old_error"]).sum()),
                unique=int(len(np.unique(x["top"][sel, 0]))),
                most_used=int(np.bincount(x["top"][sel, 0]).max()),
            )
            for k, x in data.items()
        },
        contrasts={a + " vs " + c: compare(a, c) for a, c in comparisons()},
    )


def audit_order(idx, ranks, parts, calm):
    data = {}
    for tag, d in ranks.items():
        old = np.take_along_axis(idx.eight, d["eight"].argmax(1)[:, None], axis=1)
        data[tag] = dict(
            top=d["top"],
            margin=d["cos"][:, 0] - d["cos"][:, 1],
            order=matches(parts, idx.m, d["top"]),
            old_order=matches(parts, idx.m, old)[:, 0],
        )
    sel = dict(all=np.arange(len(calm)), complex=np.flatnonzero(calm))
    main = {k: panel(idx, data, v) for k, v in sel.items()}

    def verdict(control):
        return all(
            x["contrasts"][
                arm + " vs " + ("price" if control == "price" else arm + "-init")
            ]["outcome"]
            == "pass"
            for x in main.values()
            for arm in CFG["arms"]
        )

    report = dict(
        panels=main,
        training_gain=verdict("init"),
        above_price=verdict("price"),
        both=verdict("init") and verdict("price"),
        semantic_claim=False,
        independent_review=False,
    )
    arrays = {"complex": calm}
    for name, z in data.items():
        for k in ("order", "old_order", "margin"):
            arrays[name + "_" + k] = z[k]
    return report, arrays


def reproduce(report):
    expected = read(ROOT / "configs/reproduction.json")
    for name, p in report["panels"].items():
        assert p["queries"] == (SCOPE["size"] if name == "all" else expected["complex"])
        np.testing.assert_allclose(
            p["methods"]["price"]["scales"],
            expected["anchors"][name],
            rtol=0,
            atol=1e-12,
        )


def restricted(ranks, sim, calm, orders):
    # Compare methods on exactly the same five price neighbors. Break ties by original library ID.
    n = len(calm)
    top = ranks["price"]["top"]
    rows = np.arange(n)
    r = {}
    extra = {}
    for k, s in sim.items():
        assert s.shape == (n, 5) and np.isfinite(s).all()
        order = np.lexsort((top, -s), axis=1)
        extra[k + "_shortlist_cos"] = s
        extra[k + "_shortlist_place"] = order[:, 0]
        r[k] = (order[:, 0], orders[rows, order[:, 0]].mean(1))
    out = {}
    for name, z in [("all", np.arange(n)), ("complex", np.flatnonzero(calm))]:
        out[name] = dict(
            methods={
                k: dict(
                    score=float(v[z].mean()), changed_vs_price=int((ix[z] != 0).sum())
                )
                for k, (ix, v) in r.items()
            },
            gain={
                a + " vs " + b: float((r[a][1][z] - r[b][1][z]).mean())
                for a, b in comparisons()
            },
            uniform=float(orders[z].mean()),
        )
    return out, extra
