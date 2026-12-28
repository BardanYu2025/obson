"""Address-first transfer probes. No truth-based candidate selection or model updates."""

import numpy as np
import torch
from .data import quotes, triples
from .writer import position, ridge
from .identity import CFG


def crossings(q, n):
    bars = q[:, -n:].reshape(len(q), 16, -1, 4)
    a = bars[:, :8, :, 1].max(2)[:, :, None]
    high = bars[:, 8:, :, 1].max(2)[:, None, :]
    low = bars[:, 8:, :, 2].min(2)[:, None, :]
    return ((a < high) & (a > low)).astype(float) - ((a > high) | (a < low)).astype(
        float
    )


def board_counts(t, p):
    yes, no = t > 0, t < 0

    # For pair of early rows i,j count columns i+,j- and i-,j+.
    # Columns with a tie are never credited. Count both orientations once overall.
    def opposite(a, b):
        return a.astype(np.int64) @ b.swapaxes(1, 2).astype(np.int64)

    def count(m):
        return (m * m.swapaxes(1, 2)).sum((1, 2)) / 2

    u = opposite(yes, no)
    v = opposite(yes & (p > 0), no & (p < 0))
    pos = opposite(yes & (p > 0), no)
    neg = opposite(yes, no & (p < 0))
    den = count(u)

    def rate(m):
        return (m * u.swapaxes(1, 2)).sum((1, 2)) / (2 * den).clip(1)

    out = np.stack([den > 0, count(v) / den.clip(1), rate(pos), rate(neg)], 1)
    assert ((out >= 0) & (out <= 1)).all()
    return out


def masks(w):
    q = w.price
    c = q[:, :, 3]
    earlier = q[:, -128:-32]
    top = earlier[:, :, 1].max(1)
    low = earlier[:, :, 2].min(1)
    width = top - low
    test = q[:, -32:, 1] >= top[:, None]
    peak = c.argmax(1)
    valley = c.argmin(1)
    spread = q[:, -512:, 1].max(1) - q[:, -512:, 2].min(1)
    return dict(
        seen=~w.held,
        held=w.held,
        reversal=(c[:, 255] - c[:, 0]) * (c[:, -1] - c[:, 255]) < 0,
        up_high_first=(c[:, -1] > c[:, 0]) & (peak < valley),
        up_low_first=(c[:, -1] > c[:, 0]) & (peak > valley),
        down_high_first=(c[:, -1] < c[:, 0]) & (peak < valley),
        down_low_first=(c[:, -1] < c[:, 0]) & (peak > valley),
        breakout=(width < 0.4 * spread) & ((c[:, -1] > top) | (c[:, -1] < low)),
        repeated=(test[:, 1:] & ~test[:, :-1]).sum(1) >= 2,
    )


def support(w):
    # Count eligible boards before inference, never feed the mask to the reader.
    out = {}
    for name, m in masks(w).items():
        if name not in ("seen", "held"):
            continue
        q = w.price[m]
        for n in CFG["transfer_spans"]:
            a = crossings(q, n)
            ok = board_counts(a, a)[:, 0] > 0
            _, b = np.unique(w.blocks[m][ok], return_counts=True)
            eff = float(b.sum() ** 2 / max(1, b @ b))
            prod = len(np.unique(w.product[m][ok]))
            out[f"{name}-{n}"] = dict(
                n=len(q), boards=int(ok.sum()), products=prod, effective=eff
            )
            if ok.sum() < 200 or eff < 16 or prod < 5:
                raise ValueError(out)
    return out


def labels(w, full=True):
    x, s, _ = quotes(w)
    # Non-adjacent history: early reference, final quarter query, middle skipped.
    a, b = position(x[:, -128:], x[:, 128:256])
    y = dict(rank=a, distance=b)
    for n in CFG["transfer_spans"]:
        y[f"board{n}"] = torch.from_numpy(crossings(w.price, n).reshape(len(w), 64))
    if full:
        for n in CFG["training_spans"] + CFG["transfer_spans"]:
            y[f"span{n}"] = position(x[:, -n:], x[:, -n:])[0]
        y["amplitude"] = (x[:, :, 1].amax(1) - x[:, :, 2].amin(1))[:, None] * s[:, None]
        y["direction"] = torch.sign(x[:, -1, 3:4] - x[:, 0, 0:1])
    return y


def read_fit(x, y):
    mu = x.double().mean(0)
    mean = y.double().mean(0)
    w, info = ridge(x.double() - mu, y.double() - mean)
    return (mu, w, mean), info


def answer(x, fit):
    mu, w, mean = fit
    return (x.double() - mu) @ w + mean


def similarity(x, index):
    v = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-20)
    i, j, k = index.T
    return (v[i] * (v[j] - v[k])).sum(1)


def retrieval(w, content, truth, pred):
    ids = triples(w)
    scalar = similarity(content, ids)
    out = {}
    for name, spans in [
        ("taught", CFG["training_spans"]),
        ("unseen", CFG["transfer_spans"]),
    ]:
        d = np.stack([similarity(truth[f"span{n}"].numpy(), ids) for n in spans], 1)
        p = np.stack([similarity(pred[f"span{n}"], ids) for n in spans], 1)
        strong = (d.max(1) >= 0.1) & (d.min(1) <= -0.1)
        score = (p * d > 0) | (abs(d) < 0.1)
        plain = (scalar[:, None] * d > 0) | (abs(d) < 0.1)
        for key, mask in [
            ("all", np.ones(len(d), bool)),
            ("reserved_query", w.held[ids[:, 0]]),
        ]:
            take = strong & mask

            def by_range(eligible):
                per = {}
                for i, n in enumerate(spans):
                    use = eligible & (d[:, i] != 0)

                    def win(x):
                        return (
                            float((x[use] * d[use, i] > 0).mean())
                            if use.any()
                            else None
                        )

                    per[str(n)] = dict(
                        n=int(use.sum()),
                        conditional=win(p[:, i]),
                        raw_cosine=win(scalar),
                    )
                return per

            out[f"{name}_{key}"] = dict(
                groups=int(mask.sum()),
                conflicts=int(take.sum()),
                conditional=float(score[take].all(1).mean()) if take.any() else None,
                # With one fixed preference, the opposite signs cannot both be correct.
                raw_cosine=float(plain[take].all(1).mean()) if take.any() else None,
                raw_all_correct_impossible_by_design=True,
                per_range=by_range(mask),
                conflict_per_range=by_range(take),
            )
    return out


def components(truth, pred, means):
    values = []
    for key in ("rank", "distance"):
        t = truth[key].numpy()
        values.extend(
            [np.square(t - pred[key]).mean(1), np.square(t - means[key]).mean(1)]
        )
    pieces = []
    for n in CFG["transfer_spans"]:
        k = f"board{n}"
        t = truth[k].numpy().reshape(-1, 8, 8)
        p = pred[k].reshape(-1, 8, 8)
        pieces.append(
            np.column_stack(
                [
                    *values,
                    (t > 0).sum((1, 2)),
                    (t < 0).sum((1, 2)),
                    ((t > 0) & (p > 0)).sum((1, 2)),
                    ((t < 0) & (p < 0)).sum((1, 2)),
                    board_counts(t, p),
                ]
            )
        )
    return np.stack(pieces, 1)


def metrics(c):
    # Supports a leading axis of paired resamples. Equal weight per unseen span.
    def ratio(i, j):
        return c[..., i] / np.maximum(c[..., j], 1e-24)

    return np.stack(
        [
            0.5 * (ratio(0, 1) + ratio(2, 3)),
            0.5 * (ratio(6, 4) + ratio(7, 5)),
            ratio(9, 8),
            ratio(10, 8),
            ratio(11, 8),
        ],
        -1,
    )


def report(c):
    names = ("background_error", "balanced", "four", "hard_positive", "hard_negative")
    v = c.sum(0)
    r = metrics(v)

    def row(x):
        return dict(zip(names, x.tolist(), strict=True))

    return dict(
        n=len(c),
        **row(r.mean(0)),
        spans={
            str(k): dict(
                **row(r[i]),
                mothers=int(v[i, 8]),
                yes=int(v[i, 4]),
                no=int(v[i, 5]),
                ties=int(64 * len(c) - v[i, 4] - v[i, 5]),
            )
            for i, k in enumerate(CFG["transfer_spans"])
        },
    )


def probe(x, t, y, truth, w, save_fit=None, full=True):
    # Independent historical fit, then unconditional prediction on every row.
    sizes = [v.shape[1] for v in y.values()]
    fit, info = read_fit(x, torch.cat(list(y.values()), 1).to(x.device))
    if save_fit is not None:
        save_fit(dict(coefficients=[v.cpu() for v in fit], keys=list(y), sizes=sizes))
    p = answer(t, fit)
    if not torch.isfinite(p).all():
        raise FloatingPointError("probe")
    pred = dict(zip(y, [v.cpu().numpy() for v in p.split(sizes, 1)], strict=True))
    means = dict(zip(y, [v.cpu().numpy() for v in fit[-1].split(sizes)], strict=True))
    c = components(truth, pred, means)
    out = dict(solver=info, all=report(c))
    for k, m in masks(w).items():
        if m.any() and (full or k in ("seen", "held")):
            out[k] = report(c[m])
    if full:
        out["retrieval"] = retrieval(w, t.cpu().numpy(), truth, pred)
        d = truth["direction"].numpy()
        out["direction"] = float((d * pred["direction"] > 0)[d != 0].mean())
        out["amplitude_mae_bp"] = float(
            abs(truth["amplitude"].numpy() - pred["amplitude"]).mean()
        )
    return out, c


def paired(c, other, groups):
    ids, g = np.unique(groups, return_inverse=True)
    buf = np.zeros((len(ids), 2, *c.shape[1:]))
    np.add.at(buf, g, np.stack([c, other], 1))
    counts = np.random.default_rng(51717).multinomial(
        len(ids), np.ones(len(ids)) / len(ids), CFG["bootstrap"]
    )
    a = metrics(
        (counts @ buf.reshape(len(ids), -1)).reshape(len(counts), *buf.shape[1:])
    ).mean(2)
    diff = a[:, 0] - a[:, 1]
    diff[:, 0] *= -1
    return dict(
        groups=len(ids),
        benefit_ci95=np.quantile(diff, [0.025, 0.975], axis=0).T.tolist(),
    )


def decide(w, rows):
    result = {}
    for k, m in [("seen", ~w.held), ("held", w.held)]:
        x = rows["trained"][m]
        a = metrics(x.sum(0)).mean(0)
        checks = {}
        for arm, c in rows.items():
            if arm == "trained":
                continue
            b = metrics(c[m].sum(0)).mean(0)
            time = paired(x, c[m], w.blocks[m])
            product = paired(x, c[m], w.product[m])
            intervals = np.array([time["benefit_ci95"], product["benefit_ci95"]])
            simple = (
                a[0] <= 0.95 * b[0]
                and a[1] > b[1]
                and (arm != "original" or a[1] >= b[1] + 0.02)
                and (intervals[:, :2, 0] > 0).all()
            )
            hard = (intervals[:, 2:, 0] > 0).all()
            checks[arm] = dict(
                simple=bool(simple), complex=bool(hard), time=time, product=product
            )
        refs = ("original", "fixed", "shuffled")
        mechanism = all(checks[r]["simple"] for r in refs)
        complex_ok = mechanism and all(checks[r]["complex"] for r in refs)
        result[k] = dict(
            vs=checks,
            mechanism=mechanism,
            complex=complex_ok,
            beyond_raw=complex_ok
            and all(
                checks[r]["simple"] and checks[r]["complex"]
                for r in ("raw", "raw_trained")
            ),
        )
    return result
