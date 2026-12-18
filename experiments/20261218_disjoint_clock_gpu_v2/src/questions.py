"""Original addresses, negative controls and quote-domain upper bounds."""

import numpy as np

from .identity import CFG
from .matching import matching, verify
from .panel import quote
from .relative import relative, restore

END = np.array([48, 113, 175, 237, 308, 362, 438, 499])
ORIGINAL = {"far": END[:4] - 31, "profile": np.array([33]), "opposed": END - 31}
TURN = np.arange(64, 512, 64) - 1 + 31
PHASE = TURN[None, :] - np.arange(64)[:, None]
OBS = np.array([0, 1, 32, 33, 64])


def direction(x):
    c = x.astype("f8").cumsum(-1)
    return np.sign((c[..., 31:] - c[..., :-31]).round(9)).astype("i1")


def contrast(x):
    c = np.pad(x.astype("f8").cumsum(1), ((0, 0), (1, 0)))
    m = (c[:, 47:] - c[:, :-47]) / 47
    return np.sign((m[:, :81] - m[:, 129:210]).round(9)).astype("i1")


def event(uv):
    a, b = np.moveaxis(np.asarray(uv, dtype=np.float64).round(9), -1, 0)
    return np.where(((a > 0) & (b < 0)) | ((a < 0) & (b > 0)), np.sign(a), 0).astype(
        "i1"
    )


def rv(fields):
    return fields[..., 0] + fields[..., 1], abs(fields[..., 1]) + fields[
        ..., 2
    ] + fields[..., 3]


def fields(bars, p, rows, side=0, n=512, offset=1):
    q = quote(bars, rows[:, side] + offset, n)
    return relative(q) / p["scale"][rows[:, 2], None, None]


def coverage(rows, counts, paired=False):
    used = rows[counts > 0]
    b, w = np.unique(used[:, 3], return_inverse=True)
    mass = np.bincount(w, weights=counts[counts > 0])
    if not len(mass):
        raise ValueError("empty task")
    eff = float(mass.sum() ** 2 / (mass @ mass))
    pro = len(np.unique(used[:, 2]))
    ok = (
        len(b) >= CFG["min_blocks"]
        and eff >= CFG["min_effective"]
        and pro >= (CFG["min_pair_products"] if paired else CFG["min_products"])
        and (not paired or len(used) >= CFG["min_pairs"])
    )
    return dict(
        blocks=len(b),
        effective=eff,
        products=pro,
        eligible=bool(ok),
        questions=int(counts.sum()),
        parents=len(used),
    )


def strata(rows, y):
    """The score and its calendar mass use exactly the same two-sided products."""
    if y.ndim != 2 or len(y) != len(rows) or not np.isin(y, (-1, 0, 1)).all():
        raise ValueError("invalid question grid")
    for pr in np.unique(rows[:, 2]):
        i = np.flatnonzero(rows[:, 2] == pr)
        masks = (y[i] == -1, y[i] == 1)
        count = [int(v.sum()) for v in masks]
        yield pr, i, masks, count, all(count)


def balanced_coverage(rows, y):
    """Check time concentration of the actual macro score, without model outputs."""
    raw = coverage(rows, (y != 0).sum(1))
    days, index = np.unique(rows[:, 3], return_inverse=True)
    mass = np.zeros(len(days))
    kept = 0
    scored = 0
    for _, i, masks, count, valid in strata(rows, y):
        if not valid:
            continue
        kept += 1
        scored += sum(count)
        for mask, n in zip(masks, count, strict=True):
            mass += np.bincount(index[i], weights=mask.sum(1) / n, minlength=len(days))
    if not kept:
        raise ValueError("no two-sided products")
    mass /= 2 * kept
    if not np.isclose(mass.sum(), 1, atol=1e-12, rtol=0):
        raise ArithmeticError("score mass")
    effective = float(1 / (mass @ mass))
    blocks = int(np.count_nonzero(mass))
    # No fallback to the more favorable scheme. Raw eligibility stays separate.
    return dict(
        **{k: raw[k] for k in ("products", "parents", "questions")},
        raw_effective=raw["effective"],
        raw_blocks=raw["blocks"],
        raw_eligible=bool(raw["eligible"] and kept >= CFG["min_products"]),
        weighting="equal_product_then_direction",
        balanced_products=kept,
        scored_questions=scored,
        blocks=blocks,
        effective=effective,
        block_weights={str(b): float(m) for b, m in zip(days, mass, strict=True)},
        eligible=bool(
            blocks >= CFG["min_blocks"]
            and kept >= CFG["min_products"]
            and effective >= CFG["min_effective"]
        ),
    )


def pair_panel(runs, bars, p):
    r = p["turnpairs"]
    loc = np.array([v[4] for v in runs])
    if np.any(np.diff(loc) <= 0):
        raise ValueError("catalog order")
    refs = np.searchsorted(loc, r[:, 0], side="right") - 1
    names = []
    for (start, _, pr, block), idx in zip(r, refs, strict=True):
        prod, contract, period, part, i, n = runs[idx]
        if (
            prod != p["names"][pr]
            or period != 1
            or part != "development"
            or not i <= start <= i + n - 576
            or int(bars["m"][start + 575]) // 40320 != block
        ):
            raise ValueError("pair identity")
        names.append((prod, contract))
    ids = np.unique(np.array(names), axis=0, return_inverse=True)[1].reshape(-1)
    raw = bars["x"][r[:, 0, None] + np.arange(576), 3]
    y = np.rint(10000 * raw).astype("i8")
    if np.max(abs(y - 10000 * raw)) > 1.0e-5:
        raise ValueError("quote lattice")
    pairs, _ = matching(y, ids, r[:, 3])
    label = verify(y, ids, r[:, 3], pairs)
    rows = r[pairs[:, 0]].copy()
    rows[:, 1] = r[pairs[:, 1], 0]
    return rows, pairs[:, 2], label


def swap(rows):
    # One common derangement within each market block, preserving product if possible.
    rng = np.random.default_rng(51321)
    a = np.arange(len(rows))
    for b in np.unique(rows[:, 3]):
        ii = np.flatnonzero(rows[:, 3] == b)
        if len(ii) < 2:
            raise ValueError("cannot swap a solitary block")
        loose = []
        for pr in np.unique(rows[ii, 2]):
            idx = rng.permutation(ii[rows[ii, 2] == pr])
            if len(idx) == 1:
                loose += idx.tolist()
            else:
                a[idx] = np.roll(idx, 1)
        if len(loose) == 1:
            j = ii[ii != loose[0]][0]
            a[loose[0]], a[j] = a[j], a[loose[0]]
        elif loose:
            a[loose] = np.roll(loose, 1)
    if (a == np.arange(len(a))).any() or len(np.unique(a)) != len(a):
        raise ValueError("broken swap")
    return a


def clean_prices(q):
    # Check equality against source quote precision, including zero price changes.
    x = relative(q)
    if not np.array_equal(np.rint(1e4 * restore(x, q[:, 0, 0])), np.rint(1e4 * q)):
        raise ValueError("OHLC input roundtrip")
    c = q[:, :, 3]
    r, v = rv(x)
    if not np.array_equal(direction(r), np.sign(c[:, 31:] - c[:, :-31])):
        raise ValueError("direction address")
    if not np.array_equal(
        contrast(v), contrast(10000 * np.log(q[:, :, 1] / q[:, :, 2]))
    ):
        raise ValueError("range address")
    return r, v


def qualify(runs, bars, p):
    # No model predictions. Use only after the original panel has been locked.
    rows, where, labels = pair_panel(runs, bars, p)
    p.update(pairs=rows, where=where, labels=labels, swap=swap(p["turn"]))
    support = {}
    for key in ["single", "opposite"]:
        ru = p[key]
        lists = {}
        for i in range(0, len(ru), 256):
            w = ru[i : i + 256]
            r, v = clean_prices(quote(bars, w[:, 0] + 1, 512))
            y = direction(r)
            if key == "single":
                tasks = {"far": y[:, :225], "profile": contrast(v)}
            else:
                b, _ = clean_prices(quote(bars, w[:, 1] + 1, 512))
                tasks = {"opposed": np.where(y * direction(b) < 0, y, 0)}
            for name, value in tasks.items():
                lists.setdefault(name, []).append(value)
        for name, data in lists.items():
            y = np.concatenate(data)
            info = balanced_coverage(ru, y)
            # Restore the first protocol's gate. Keep the later weighted estimate in a separate field.
            support[name] = dict(
                blocks=info["raw_blocks"],
                effective=info["raw_effective"],
                eligible=info["raw_eligible"],
                questions=info["questions"],
                parents=info["parents"],
                products=info["products"],
                balanced_products=info["balanced_products"],
                supplement=info,
            )
    for key in ("turn", "pairs"):
        ru = p[key]
        counts = []
        for i in range(0, len(ru), 192):
            w = ru[i : i + 192]
            for side in range(1 if key == "turn" else 2):
                n = 575 if key == "turn" else 576
                q = quote(bars, w[:, side], n)
                r, _ = clean_prices(q)
                c = q[:, :, 3]
                ix = (
                    np.broadcast_to(TURN, (len(q), len(TURN)))
                    if key == "turn"
                    else where[i : i + len(w), None]
                )
                b = np.arange(len(q))[:, None]
                u = c[b, ix] - c[b, ix - 1]
                v = c[b, ix + 1] - c[b, ix]
                truth = event(np.stack((u, v), -1))
                if key == "pairs" and not np.array_equal(
                    truth[:, 0], labels[i : i + len(w), side]
                ):
                    raise ValueError("wrong pair")
                # Every legal endpoint must address this same interior event.
                shifts = np.arange(64) if key == "turn" else OBS
                local = ix[:, None, :] - shifts[None, :, None]
                if local.min() < 1 or local.max() > 510:
                    raise ValueError("unconfirmed event")
                global_i = local + shifts[None, :, None]
                seq = np.rint(
                    np.stack((r[b[:, None], global_i], r[b[:, None], global_i + 1]), -1)
                    * 1e9
                )
                if not np.all(event(seq) == truth[:, None]):
                    raise ValueError("shifted label")
                if side == 0:
                    counts.extend((truth != 0).sum(1))
        support[key] = coverage(ru, np.asarray(counts), key == "pairs")
    if not all(e["eligible"] for k, e in support.items() if k != "opposed"):
        raise ValueError(f"Insufficient address coverage {support}")
    return support


def synthetic():
    # No development windows are used for the controlled, equal-background pulses.
    n = CFG["synthetic_cases"]
    rng = np.random.default_rng(97011)
    r = rng.standard_t(7, (n, 576))
    gap = rng.normal(size=r.shape) * (rng.random(r.shape) < 0.06)
    x = np.stack([gap, r - gap, *rng.exponential(0.35, (2, *r.shape))], -1)
    pos = TURN[np.arange(n) % len(TURN)]
    amp = 2 * np.sqrt((r[:, :512] ** 2).mean(1))
    x = np.repeat(x[:, None], 2, axis=1)
    for j, s in enumerate([1, -1]):
        x[np.arange(n), :, pos + j, 0] = 0
        x[np.arange(n), :, pos + j, 1] = s * amp[:, None] * np.array([1, -1])
    return x, pos, np.tile([1, -1], (n, 1))
