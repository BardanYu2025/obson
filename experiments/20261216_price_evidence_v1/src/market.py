"""Read only the pinned market and previously exported development vectors."""

import numpy as np
from .search import (
    P,
    S,
    sha,
    read,
    write,
    read_region,
    similarity,
    ranks,
    supports,
    score,
    labels,
)
from .panel import canonical, question, fixed_views, score as joint, anchor_code
from .legacy import timeline, select, digest


def bank(directory, bars, runs, period, part):
    arrays = {}
    for seed in [42, 43] if period == 1 else [42]:
        f = directory / (
            f"calibration-{seed}.npz"
            if part == "calibration"
            else f"rows-{seed}-{period}.npz"
        )
        assert sha(f) == S["members"][f.name]["sha256"]
        with np.load(f, allow_pickle=False) as z:
            index = z["offset"]
            assert digest(index) == S["addresses"][part + str(period)]["offsets"]
            if seed == 42:
                prod, block = z["product"], z["block"]
            else:
                assert np.array_equal(prod, z["product"]) and np.array_equal(
                    block, z["block"]
                )
            for key in ["current", "current_zero"]:
                arrays[key + str(seed)] = z[key]
    run_ix = np.searchsorted([g[4] for g in runs], index, side="right") - 1
    seen = {}
    for i, p, g, b in zip(index, prod, run_ix, block, strict=True):
        product, _, per, split, j, n = runs[g]
        assert (
            product == p
            and per == period
            and split == part
            and p not in S["holdout"]
            and j <= i
            and i + 513 <= j + n
        )
        first, last = map(int, bars["m"][[i, i + 512]])
        assert (
            first > seen.get(p, -1) and first // (1440 * (84 if per == 15 else 28)) == b
        )
        seen[p] = last
    q = bars["x"][index[:, None] + np.arange(1, 513), :4] * 10000
    assert np.isfinite(q).all() and abs(q - np.rint(q)).max() < 1e-5
    # One random query per finished chart. No label, model or calendar dependent selection.
    starts = np.random.default_rng(
        P["draw_seed"] + period + int(part == "calibration") * 100
    ).integers(0, 513 - sum(P["field_lengths"]), len(index))
    return np.rint(q).astype("i8"), arrays, prod, block, index, starts


def retrieval(a, b, cal, dev, y, z, seed):
    _, _, p, _, _, _ = cal
    _, _, q, blocks, _, _ = dev
    pp = np.unique(p)
    assert np.array_equal(pp, np.unique(q))
    _, ind = np.unique(blocks, return_inverse=True)
    rng = np.random.default_rng(seed)
    support = []
    for k in [0, 1]:
        subset = np.flatnonzero(np.isin(p, pp[k::2]))
        if min((y[subset] == i).sum() for i in [1, -1]) < P["per_class"]:
            return dict(eligible=False)
        support.append(subset[supports(y[subset], rng)])
    res = {}
    for key in a:
        out = np.empty((len(z), P["repeats"]))
        for k in [0, 1]:
            learn = np.isin(p, pp[k::2])
            test = np.isin(q, pp[1 - k :: 2])
            draw = np.searchsorted(np.flatnonzero(learn), support[k])
            out[test] = ranks(similarity(a[key][learn], b[key][test]), draw)
        credit, den, prec = score(z, out, q, ind)
        if not den.sum():
            return dict(eligible=False)
        res[key] = dict(
            auc=float((credit.sum(0) / den.sum()).mean()),
            cells=int(den.sum()),
            p10=float(prec.mean()),
            block_credit=credit.mean(1).tolist(),
            count=den.tolist(),
        )
    return dict(eligible=True, support=digest(np.stack(support)), scores=res)


def legacy_search(cal, dev):
    def prepare(m):
        q, arr, *_ = m
        # The historical repeated-entry task is the first pair of draws.
        return {**arr, "late": read_region(write(q), 384)}, labels(q[:, :, 3])[
            "repeated"
        ]

    a, y = prepare(cal)
    b, z = prepare(dev)
    return retrieval(a, b, cal, dev, y, z, P["seed"])


def activity(v):
    """Flatten time by cumulative activity, symmetrically across all channels."""
    rate = np.max(v, axis=2)
    age = rate.cumsum(1) - rate
    return np.concatenate(
        [
            np.einsum("bt,btf->bf", np.exp(-age / tau), v) / tau
            for tau in (0.5, 1, 2, 4)
        ],
        1,
    )


def relation_profile(local, L, aligned=False):
    """An untrained competitor gets the same address. No first-hit times or labels."""
    a = local[:, :L]
    x = local[:, L:]
    u = a[:, :, 0].max(1, keepdims=True)
    b = a[:, :, 1].min(1, keepdims=True)
    # All four field comparisons are used in both directions.
    d = np.stack([x[:, :, 0] - u, x[:, :, 2] - u, b - x[:, :, 1], b - x[:, :, 2]], -1)
    if aligned:
        return activity((d > 0).astype(float))
    # Preserve early vs late occupancy, not the first-hit answer.
    return np.concatenate(
        [(seg > 0).mean(1) for seg in np.array_split(d, 8, axis=1)], 1
    )


def field_views(m):
    q, arr, _, _, _, starts = m
    L, R = P["field_lengths"]
    normed = canonical(q)
    assert np.abs(normed).max() < 2**52
    views = fixed_views(normed)
    responses = {}
    for side in (1, -1):
        one = {}
        for key, levels in views.items():
            y = question(levels, starts, side, L, R)
            # An explicit formula-aware comparison, separate from exemplar ranking.
            one[key] = y
        assert np.array_equal(one["raw"], question(q, starts, side, L, R))
        responses[str(side)] = one
    # After saving choose the indicated region and standardize the local chart.
    # The exemplar kernel does not use the rule or the direction.
    bank = {}
    for key, levels in views.items():
        local = levels[
            np.arange(len(q))[:, None], starts[:, None] + np.arange(L + R), 1:
        ].astype(float)
        bank["profile_" + key] = relation_profile(local, L)
        bank["activity_" + key] = relation_profile(local, L, True)
        center = local[:, :, 2].mean(1)
        scale = local[:, :, 2].std(1)
        bank[key] = (local - center[:, None, None]).reshape(
            len(local), -1
        ) / np.maximum(1e-8, scale[:, None])
    return responses, dict(**arr, **bank)


def witnesses(q, starts, side, labels):
    """Change only the first outside price to the previous limit, leave closes intact.
    This is a counterfactual, not a quote. Count only exact full-code collisions.
    """
    left, right = P["field_lengths"]
    field = 1 if side == 1 else 2
    ix = np.flatnonzero(np.isin(labels[:, 0], (1, 3)))
    if not len(ix):
        return dict(eligible=0, pairs=0)
    old = canonical(q[ix])
    j = np.arange(len(ix))
    start = starts[ix]
    before = old[j[:, None], start[:, None] + np.arange(left), field] * side
    level = before.max(1) * side
    t = start + left + labels[ix, 1]
    copy = old.copy()
    copy[j, t, field] = level
    keep = (side * level > side * old[j, t, 3]) & (side * level >= side * old[j, t, 0])
    idx = np.flatnonzero(keep)
    if not len(idx):
        return dict(eligible=len(ix), pairs=0)
    y = canonical(copy[idx])
    new = question(y, start[idx], side, left, right)
    same = (anchor_code(old[idx]) == anchor_code(y)).all(1)
    assert (new[:, 1] != labels[ix[idx], 1]).all()
    ids = ix[idx[same]]
    return dict(
        eligible=len(ix),
        valid=len(idx),
        pairs=len(ids),
        address_rows=digest(ids),
        class_changed=int((new[same, 0] != labels[ids, 0]).sum()),
    )


def field_panel(m, folder, name, reference=None):
    q, _, products, blocks, idx, starts = m
    ys, emb = field_views(m)
    report = dict(
        n=len(idx),
        products=len(np.unique(products)),
        blocks=len(np.unique(blocks)),
        sides={},
        address_hash=digest(idx),
        query_hash=digest(starts),
        largest_grid_magnitude=int(np.abs(canonical(q)).max()),
    )
    xx = dict(ix=idx, start=starts, block=blocks, product=products)
    for s, by in ys.items():
        y = by["raw"]
        n = np.bincount(y[:, 0], minlength=4)
        data = dict(counts=n.tolist(), labels=digest(y))
        if name == "development1":
            data["collision"] = witnesses(q, starts, int(s), y)
            data["known_rule"] = {k: joint(y, z, blocks) for k, z in by.items()}

            def classes(y):
                return np.where(y[:, 0] == 3, 1, np.where(y[:, 0] == 2, -1, 0))

            data["example_only"] = retrieval(
                reference[1],
                emb,
                reference[2],
                m,
                classes(reference[0][s]["raw"]),
                classes(y),
                P["seed"] + int(s),
            )
            data["unrelated"] = joint(y, np.roll(y, len(y) // 2, axis=0), blocks)
        report["sides"][s] = data
        for k, z in by.items():
            xx[s + "_" + k] = z
    np.savez_compressed(folder / (name + ".npz"), **xx)
    return report, (ys, emb, m)


def swaps(runs, bars):
    parents, _ = timeline(runs, bars, 1, "development")
    result = {}
    for key, f in [("high", 1), ("low", 2)]:
        panel, info = select(bars, parents, f)
        assert info == S["old_order"]["development"][key]
        score = []
        for sl in np.array_split(panel["ix"], 20):
            q = np.rint(bars["x"][sl[:, None] + np.arange(1023), :4] * 10000).astype(
                "i8"
            )
            alt = q.copy()
            alt[:, 254:256, f] = q[:, 255:253:-1, f]
            valid = np.ones(len(q), dtype=bool)
            for t in [512, 513, 639, 1023]:
                for z in (q, alt):
                    state = anchor_code(canonical(z[:, t - 512 : t]))
                    if t == 1023:
                        if z is q:
                            old = state
                        else:
                            assert np.array_equal(old, state)
                        continue
                    row = state[:, 255 - (t - 512)] // 28
                    pred = (row // 3 if f == 1 else row % 3).astype(int) - 1
                    valid &= pred == np.sign(z[:, 255, f] - z[:, 254, f])
            score.extend(valid)
        result[key] = dict(**info, protected=int(sum(score)))
    return result


def run(cache, ref, out):
    for k, h in S["cache"].items():
        assert sha(cache / k) == h
    runs = read(cache / "catalog.json")["runs"]
    bars = np.memmap(
        cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    cal = bank(ref, bars, runs, 1, "calibration")
    dev = bank(ref, bars, runs, 1, "development")
    old = legacy_search(cal, dev)
    for k, t in S["legacy"].items():
        for metric in ("auc", "precision10"):
            assert (
                abs(
                    old["scores"][k]["p10" if metric == "precision10" else metric]
                    - t[metric]
                )
                < 1e-10
            )
    audit = {"legacy": old, "protected": swaps(runs, bars)}
    audit["calibration1"], reference = field_panel(cal, out, "calibration1")
    for period in (1, 5, 15):
        key = "development" + str(period)
        audit[key] = field_panel(
            dev if period == 1 else bank(ref, bars, runs, period, "development"),
            out,
            key,
            reference,
        )[0]
    return audit
