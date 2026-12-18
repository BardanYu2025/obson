"""Order from time modes only. No fitting, price column or in-batch labels."""

import numpy as np

from .statistics import dates, scalar


def halves(a, parity):
    # [n,512,c] -> [n,16,c]. At evaluation each mask is alternating,
    # so the 16 visible samples in a half never use the other view's time.
    if a.ndim != 3 or a.shape[1] != 512:
        raise ValueError("bad panel")
    x = a if parity is None else a[:, parity::2]
    return x.reshape(len(x), 16, -1, x.shape[-1]).mean(2, dtype="f8")


def delta(a):
    return (a[:, 1::2] - a[:, ::2]).round(12)


def compare(a, b):
    if a.shape != b.shape or a.shape[1] != 16:
        raise ValueError("half counts")
    z = np.sum(delta(a) * delta(b), -1)
    if not np.isfinite(z).all():
        raise ValueError("invalid order")
    return (1 + np.sign(z)) * 0.5


def rotation(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    s = np.stack(
        [(a * np.roll(b, 2 * i, axis=1)).sum((1, 2)) for i in range(8)], axis=1
    )
    best = s == s.max(1, keepdims=True)
    return best[:, 0] / best.sum(1)


def order_scores(views, p):
    # Left and right sides are distinct contracts. Never shuffle encoded
    # dates into the main denominator.
    rows = p["opposite"]
    off = p["offday"]
    valid = off >= 0
    days = dates(p)
    out = {}
    raw = {}
    for key, choices in [
        ("local", [(0, 1), (1, 0)]),
        ("synchronous", [(0, 0), (1, 1)]),
        ("full", [(2, 2)]),
    ]:
        values = []
        controls = []
        cyclic = []
        for i, j in choices:
            a, b = views[0, i], views[1, j]
            values.append(compare(a, b))
            if valid.any():
                controls.append(compare(a[valid], b[off[valid]]))
            cyclic.append(rotation(a, b))
        hits = np.stack(values, 1)
        score = hits.mean((1, 2))
        raw[key] = hits
        stats = scalar(score, rows, days)
        stats.update(
            parents=len(rows),
            questions=int(hits.size),
            ties=int((hits == 0.5).sum()),
            rotation=float(np.mean(cyclic)),
            by_segment=hits.mean((0, 1)).tolist(),
        )
        if controls:
            mismatch = np.stack(controls, 1)
            raw[key + "_wrong"] = mismatch
            stats.update(
                supported=int(valid.sum()),
                on_support=float(score[valid].mean()),
                wrong_date=float(mismatch.mean()),
            )
        else:
            stats.update(supported=0, on_support=None, wrong_date=None)
        out[key] = stats
    return out, raw


def reference_views(bars, p):
    views = {k: {} for k in ("body", "absbody", "range", "log1p_range_bp")}
    for side in (0, 1):
        o, h, l, c = bars["x"][
            p["opposite"][:, side, None] + 1 + np.arange(512), :4
        ].transpose(2, 0, 1)
        body = np.log(c / o)
        spread = np.log(h / l)
        for key, x in [
            ("body", body),
            ("absbody", abs(body)),
            ("range", spread),
            ("log1p_range_bp", np.log1p(10000 * spread)),
        ]:
            for i in range(3):
                a = halves(x[..., None], i if i < 2 else None)
                # Reproduce the precision of the training arithmetic on the
                # scalar references without perturbing rotation diagnostics.
                views[key][side, i] = a
    return views
