"""Frozen linear calibration. The model never sees the order targets."""

import numpy as np
from .identity import CFG
from .inference import panel
from .questions import choose, variant, facts


from .questions import first_hit


def labels(q):
    return first_hit(np.rint(q * 10000).astype(np.int64))


def correct(scores, cells):
    return (cells >= 0) & (scores * np.where(cells % 2 == 1, 1, -1) > 0)


def summary(hit, cells):
    n = np.bincount(cells[cells >= 0], minlength=4)
    h = np.bincount(cells[hit & (cells >= 0)], minlength=4)
    v = h / np.maximum(1, n)
    return dict(
        n=n.tolist(),
        hits=h.tolist(),
        equal=float(v.mean()) if n.min() > 0 else None,
        natural=float(h.sum() / n.sum()) if n.sum() else None,
        excluded=int((cells < 0).sum()),
    )


def lower_bounds(hits, cells, blocks, groups=4):
    # Block counts are pooled before giving equal weight to each stratum.
    valid = cells >= 0
    b, idx = np.unique(blocks[valid], return_inverse=True)
    n = len(b)
    if n < 2:
        raise ValueError("missing blocks")
    packed = idx * groups + cells[valid]

    def hist(v):
        return np.bincount(packed, weights=v, minlength=n * groups).reshape(n, groups)

    den = hist(np.ones(len(idx)))
    draw = np.random.default_rng(CFG["bootstrap_seed"]).integers(
        n, size=(CFG["draws"], n)
    )
    total = den[draw].sum(1)
    if total.min() == 0:
        return None
    out = {}
    for name, h in hits.items():
        if name == "learned":
            continue
        gain = hist(hits["learned"][valid].astype(float) - h[valid].astype(float))
        dif = (gain[draw].sum(1) / total).mean(1)
        out[name] = np.quantile(dif, [0.025, 0.975]).tolist()
    return out


def features(q, z, initial):
    x = 1e4 * np.log(q / q[:, :1, :1])
    return dict(
        raw=x.reshape(len(q), -1),
        close=x[:, :, 3],
        learned=z[:, 3:],
        initial=initial[:, 3:],
    )


class Probe:
    """Same centered linear kernel and regularization. Address gates are public."""

    def __init__(self, x, y, addr=None, weight=None):
        v = x.astype(float)
        self.anchor = (
            v.mean(0) if weight is None else np.average(v, axis=0, weights=weight)
        )
        self.x = v - self.anchor
        self.s = (self.x**2).sum() / len(x)
        self.addr = addr
        if not np.isfinite(self.s) or self.s <= 0:
            raise ValueError("constant calibration")
        k = self.kernel(self.x, addr)
        w = np.ones(len(x)) if weight is None else weight
        self.coef = np.linalg.solve(k + np.diag(CFG["probe_lambda"] / w), y)

    def kernel(self, v, addr):
        k = (v @ self.x.T) / self.s
        if self.addr is not None:
            k *= (1 + (addr[:, None, :] == self.addr[None, :, :]).sum(2)) / 3.0
        return k

    def score(self, x, addr=None):
        v = self.kernel(x.astype(float) - self.anchor, addr) @ self.coef
        if not np.isfinite(v).all():
            raise ValueError("nonfinite probe")
        # Treat cancellation in the dual kernel as a tie for every probe.
        return np.where(abs(v) <= CFG["score_tie"], 0.0, v)


def inputs(net, zero, q):
    out = panel(net, q)
    return features(q, out["state"], panel(zero, q)["state"]), out["model"]


def natural(cal, dev, blocks, folder):
    q, x = cal
    r, z, p = dev
    cells, _ = labels(q)
    c, _ = labels(r)
    valid = cells >= 0
    g = cells[valid]
    weights = len(g) / (4.0 * np.bincount(g, minlength=4)[g])
    hit = {}
    for key, v in x.items():
        probe = Probe(v[valid], np.where(g % 2 == 1, 1.0, -1.0), weight=weights)
        scores = np.concatenate(
            [probe.score(z[key][i : i + 512]) for i in range(0, len(r), 512)]
        )
        hit[key] = correct(scores, c)
    # Same-bar predicted extremes are counted as ties, never as a hit.
    hit["decoded"] = correct(
        np.sign(p[:, :256, 2].argmin(1) - p[:, :256, 1].argmax(1)), c
    )
    hit["direction"] = correct(np.where(r[:, 255, 3] >= r[:, 0, 0], -1.0, 1.0), c)
    np.savez(folder / "natural.npz", cells=c, blocks=blocks, **hit)
    return dict(
        scores={k: summary(h, c) for k, h in hit.items()},
        bounds=lower_bounds(hit, c, blocks),
    )


def locations(x, a):
    y = x.reshape(len(x), 64, 8, 4)[np.arange(len(x))[:, None], a]
    return np.stack([y[..., 1].argmax(-1), y[..., 2].argmin(-1)], -1)


def paired_order(net, zero, cal, q, blocks, fixed, folder):
    cq, cx = cal
    ids, addr = choose(cq, fixed)
    y = facts(cq[ids], addr)
    # Original calibration windows only. Never train a probe on interventions.
    probes = {
        k: Probe(x[ids], np.column_stack([y.prod(1), y]), addr) for k, x in cx.items()
    }
    idx, a = choose(q, fixed)
    b = blocks[idx]
    responses = {k: [] for k in probes}
    truth, decoded = [], []
    for j in range(4):
        v = variant(q[idx], a, j)
        truth.append(facts(v, a))
        data, p = inputs(net, zero, v)
        decoded.append((locations(v, a) == locations(p, a)).all((1, 2)))
        for k, probe in probes.items():
            responses[k].append(probe.score(data[k], a))
    truth = np.stack(truth, 1)
    target = truth.prod(-1)
    assert (target.sum(1) == 0).all()
    out = {}
    hits = {}
    detail = {}
    for name, scores in responses.items():
        s = np.stack(scores, 1)
        direct = s[:, :, 0] * target > 0
        both = s[:, :, 1:].prod(-1) * target > 0
        ok = (s[:, :, 1:] * truth > 0).all(-1)
        hits[name] = direct.all(1)
        detail[name] = s
        out[name] = dict(
            single=float(direct.mean()),
            all_four=float(hits[name].mean()),
            separate=float(both.all(1).mean()),
            both_facts=float(ok.all(1).mean()),
        )
    dec = np.stack(decoded, 1)
    np.savez(
        folder / ("fixed.npz" if fixed else "conditional.npz"),
        ids=idx,
        addr=a,
        truth=truth,
        decoded=dec,
        blocks=b,
        **detail,
    )
    if hits["raw"].any() or hits["close"].any():
        raise ArithmeticError("Additive control solved the nonadditive quadruple")
    bounds = lower_bounds(hits, np.zeros(len(idx), dtype=int), b, 1)
    score = out["learned"]
    exact = float(dec.all(1).mean())
    _, counts = np.unique(b, return_counts=True)
    eligible = (
        len(ids) >= CFG["order_min"][0]
        and len(idx) >= CFG["order_min"][1]
        and len(idx) ** 2 / (counts @ counts) >= CFG["blocks_min"]
    )
    gains = all(
        score["all_four"] - out[k]["all_four"] >= 0.05 and bounds[k][0] > 0
        for k in ("raw", "initial", "close")
    )
    return dict(
        calibration=len(ids),
        development=len(idx),
        eligible=bool(eligible),
        scores=out,
        lower_upper=bounds,
        locations_all=exact,
        passes=bool(
            eligible
            and gains
            and score["single"] >= 0.70
            and score["all_four"] >= 0.20
            and exact >= 0.90
        ),
    )


def order(net, zero, data, q, out, folder):
    cq, _ = data.arrays(data.full["calibration", 1])
    x, _ = inputs(net, zero, cq)
    cal = cq, x
    blocks = np.array([r[3] for r in data.full["development", 1]])
    feat = features(q, out["state"], panel(zero, q)["state"])
    result = natural(cal, (q, feat, out["model"]), blocks, folder)
    del feat
    return dict(
        natural=result,
        conditional=paired_order(net, zero, cal, q, blocks, False, folder),
        fixed=paired_order(net, zero, cal, q, blocks, True, folder),
    )
