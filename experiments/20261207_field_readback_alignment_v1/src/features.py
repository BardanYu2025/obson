"""Frozen native-window features and exact candidate identities."""

import numpy as np


def rational(n, d):
    g = np.gcd(np.abs(n), d)
    num, den = n // g, d // g
    if np.max(np.abs(num)) >= 2**31 or np.max(den) >= 2**31:
        raise ValueError("Exact reduced ratio exceeds field key format")
    return num * (2**31) + den


def features(bars, periods):
    """Vectorized [N,T] independent windows. No information from either outside edge."""
    raw = bars["value"]
    o, h, low, c = np.moveaxis(np.rint(raw[:, :, :4] * 10000).astype(np.int64), -1, 0)
    vol, oi0, oi1 = np.moveaxis(raw[:, :, 4:], -1, 0)
    prev = np.concatenate((c[:, :1], c[:, :-1]), axis=1)
    diffs = (c - o, h - np.maximum(o, c), np.minimum(o, c) - low, c - prev)
    denominators = (o, o, o, prev)
    ratios = [n / d for n, d in zip(diffs, denominators)]
    delta = oi1 - oi0
    qty_ok = [np.isfinite(a) & (a >= 0) for a in (vol, oi0, oi1)]
    valid = np.ones((*o.shape, 6), dtype=bool)
    valid[:, 0, 3] = False
    valid[:, :, 4], valid[:, :, 5] = qty_ok[0], qty_ok[1] & qty_ok[2]
    qty = [np.where(ok, x, 0.0) for x, ok in zip((vol, oi0, oi1), qty_ok)]
    delta = np.where(valid[:, :, 5], delta, 0.0) + 0.0
    identities = [rational(n, d) for n, d in zip(diffs, denominators)]
    identities += [(qty[0] + 0.0).view(np.int64), delta.view(np.int64)]
    fields = [np.arcsinh(1000 * x) for x in ratios]
    fields += [np.log1p(qty[0]) / 10, np.arcsinh(delta) / 8]
    gap = np.arcsinh(1000 * (o - prev) / prev)
    gap[:, 0] = 0
    edge = valid[:, :, 3].astype(float)
    idle = np.zeros_like(gap)
    idle[:, 1:] = (
        np.log1p(
            np.maximum(0, np.diff(bars["time"], axis=1) - np.asarray(periods)[:, None])
        )
        / 8
    )
    x = np.stack(
        [
            *fields[:3],
            gap,
            np.log1p(qty[0]) / 10,
            np.log1p(qty[1]) / 12,
            np.log1p(qty[2]) / 12,
            edge,
            *qty_ok,
            idle,
        ],
        axis=-1,
    )
    return {
        "x": x.astype("f4"),
        "keys": np.stack(fields, -1).astype("f4"),
        "ids": np.stack(identities, -1),
        "valid": valid,
    }
