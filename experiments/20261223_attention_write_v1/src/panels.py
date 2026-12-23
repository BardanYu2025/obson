"""Finite examples distinguish an active change, address binding and semantic value."""

import numpy as np
from .identity import CFG
from .interaction import increment, move, solve, store, read, derivatives
from .frame import history, witness, turns


def length(x, mode):
    v = x.copy()
    if mode == "signed":
        v[-1] *= max(len(v) - 1, 1) ** 0.5
    return np.linalg.norm(v)


def local(n, scale, seed, mode):
    rng = np.random.default_rng(seed + n)
    x = rng.normal(size=(n, 4)) * scale
    y = rng.normal(size=(n, 4)) * scale
    back, t = solve(move(x, mode), mode)
    a, p = increment(x, mode)
    r = dict(
        n=n,
        scale=scale,
        update=float(np.linalg.norm(a)),
        l1_choice=float(abs(p).sum()),
        ratio=float(length(move(x, mode) - move(y, mode), mode) / length(x - y, mode)),
        reverse=float(abs(x - back).max()),
        iterations=t,
    )
    if n in CFG["jac_sizes"]:
        r.update(derivatives(x, mode))
    return r


def rolling(seed, cap, mode):
    f = witness(seed, cap, CFG["width"] if cap == 512 else 8 * cap)
    data = history(CFG["path_seed"], cap + 1)
    max64 = max32 = 0.0
    steps = 0
    for j in range(1, cap + 2):
        p = data[max(0, j - cap) : j]
        z = store(p, f, mode)
        pred, t = read(z.copy(), f, mode)
        approx, t2 = read(z.astype("f").astype("d"), f, mode)
        assert len(pred) == len(p)
        max64 = max(max64, float(abs(1e4 * np.log(pred / p)).max()))
        max32 = max(max32, float(abs(1e4 * np.log(approx / p)).max()))
        steps = max(steps, t, t2)
        if j == cap:
            true = turns(p[:, -1])
            estimated = turns(approx[:, -1])
            strict = dict(
                true=int((true != 0).sum()),
                hit=int(((true != 0) & (estimated == true)).sum()),
                negatives=int((true == 0).sum()),
                false=int(((true == 0) & (estimated != 0)).sum()),
                ties=int((np.diff(p[:, -1]) == 0).sum()),
                split=int(
                    ((np.diff(p[:, -1]) == 0) & (np.diff(approx[:, -1]) != 0)).sum()
                ),
            )
            impulses = []
            for i in [0, cap // 2, cap - 1]:
                q = p.copy()
                q[i, 1] += 0.2
                v = store(q, f, mode)
                d = read(v, f, mode)[0] - pred
                d[i, 1] -= 0.2
                impulses.append(
                    dict(
                        index=i,
                        error=float(abs(d).max()),
                        state_shift=float(np.linalg.norm(v - z)),
                    )
                )
    return dict(
        seed=seed,
        windows=cap + 1,
        fp64_bp=max64,
        fp32_bp=max32,
        max_iterations=steps,
        strict=strict,
        impulses=impulses,
    )


def relation(n, scale, mode, spike=False):
    # Synthetic hidden rows, not market observations. Two events switch order, same multiset.
    assert n >= 3 + int(spike)
    margins = []
    gaps = []
    remaining = []
    for a in (-1, 1):
        for b in (-1, 1):
            x = np.zeros((n, 4))
            x[0, 1], x[1, 1] = a, -a
            x[-1, :2] = (1.0, b)
            if spike:
                x[n // 2, :2] = (4.0, 0.0)
            x *= scale
            u, p = increment(x, mode)
            v = move(x, mode)
            margins.append(float((v[0, 0] - v[1, 0]) * a * b))
            gaps.append(float(abs(p[0] - p[1])))
            remaining.append(float(np.max(np.abs(solve(v, mode)[0] - x))))
    return dict(
        n=n,
        scale=scale,
        spike=spike,
        margin=min(margins),
        choice_gap=min(gaps),
        back_error=max(remaining),
    )


def counterexamples(mode):
    # Invisible-to-query histories are embedded without a response.
    x = np.eye(4)
    delta, p = increment(x, mode)
    # Concentration at a very strong but aligned positive choice.
    h = np.array([[100.0, 0.0], [-100.0, 0.0], [100.0, 0.0]])
    d, w = increment(h, mode)
    # Strong choices but vanishing Jacobian of score w.r.t. enormous keys.
    # Antipodal, unequal scales make both historical entries saturate.
    edge = []
    for value in (1.0, 10.0, 1e3, 1e6):
        t = np.array([[value, 0], [-value, 0], [4.0, 0.0]])
        u, a = increment(t, mode)
        edge.append(
            dict(
                norm=value,
                gap=float(a[0] - a[1]),
                past_update=float(np.linalg.norm(u[:-1])),
                last_update=float(np.linalg.norm(u[-1])),
            )
        )
    # A position-blind read cannot distinguish any permutation of past rows.
    t = np.array([[1.0, -2.0], [-3.0, 1.0], [0.0, 2.0], [1.0, 1.0]])
    perm = np.array([2, 0, 1, 3])
    v, vp = move(t, mode), move(t[perm], mode)
    return dict(
        orthogonal_response=float(abs(delta).max()),
        uniform=float(abs(p).max()),
        max_signed_response=float(w.max()),
        sharp_motion=float(np.linalg.norm(d)),
        saturation=edge,
        position_blind_error=float(abs(v.sum(0) - vp.sum(0)).max()),
        equivariance=float(abs(v[perm] - vp).max()),
    )


def inspect(seed, mode):
    sizes = sorted(set(CFG["sizes"] + CFG["jac_sizes"]))
    rows = [local(n, s, seed, mode) for n in sizes for s in CFG["scales"]]
    roll = rolling(seed, CFG["cap"], mode)
    jac = [r for r in rows if "minimum" in r]
    tol = CFG["atol"]
    checks = dict(
        derivative=max(r["error"] for r in jac) < tol,
        spectrum=all(
            0.5 - tol <= r["minimum"] <= r["maximum"] <= 1.75 + tol for r in jac
        ),
        pairs=all(0.5 - tol <= r["ratio"] <= 1.75 + tol for r in rows),
        inverse=max(r["reverse"] for r in rows) < tol,
        full=roll["fp64_bp"] < CFG["exact_bp"],
        wick=all(
            r["error"] < CFG["exact_bp"] and r["state_shift"] > 0
            for r in roll["impulses"]
        ),
    )
    return dict(mode=mode, seed=seed, checks=checks, samples=rows, rolling=roll)
