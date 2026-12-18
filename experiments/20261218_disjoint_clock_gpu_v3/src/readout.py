"""Frozen readouts. Calibration and inference can access only serialized vectors."""

import numpy as np
import torch

from .challenge import EDGE_IX
from .core import N
from .identity import CFG
from .order import halves
from .questions import OBS, PHASE, contrast, direction, fields, rv, synthetic
from .targets import pair_inputs, pair_question


def stored(z):
    q = np.ascontiguousarray(z, dtype="<f2")
    if not np.isfinite(q).all():
        raise FloatingPointError("stored record")
    b = q.tobytes()
    if len(b) != len(q) * CFG["storage_bytes"]:
        raise ValueError("wrong record size")
    return np.frombuffer(b, dtype="<f2").reshape(len(q), 1024)


@torch.no_grad()
def encode(model, x, parity=None):
    device = model.q.device
    out = []
    for i in range(0, len(x), CFG["evaluation_batch"]):
        v = torch.as_tensor(
            x[i : i + CFG["evaluation_batch"]], device=device, dtype=torch.float32
        )
        if v.shape[1:] != (N, 4):
            raise ValueError("only full windows")
        show = torch.ones(v.shape[:2], dtype=torch.bool, device=device)
        if parity is not None:
            show[:, 1 - parity :: 2] = False
        z = model.encode(v, show)
        out.append(stored(z.cpu().numpy()))
    return np.concatenate(out)


def structure(z, q):
    # Price column is excluded before any feature operation.
    return q @ z[:, 512:].reshape(-1, 64, 8).astype("f8")


def direct(z, at, w, b):
    d = z[:, :512, None].astype("f8")
    aux = np.concatenate([d, at], 2) @ w.T + b
    return np.concatenate([d, aux], 2)


def coefficients(model):
    return [
        v.detach().cpu().numpy().astype("f8")
        for v in (model.q, model.local.weight, model.local.bias)
    ]


def calibrate(model, bars, p, q):
    # Shared linear reader for the eight structure channels, trained on
    # calibration only. No 512 prices, endpoint identity or time of day.
    stats = np.zeros((9, 11), dtype="f8")
    for w in pieces(p["calibration"]):
        x = fields(bars, p, w)
        a = structure(encode(model, x), q).reshape(-1, 8)
        y = np.stack(rv(x), -1).reshape(-1, 2)
        f = np.column_stack([a, np.ones(len(a))])
        stats += f.T @ np.column_stack([f, y])
    n = stats[8, 8]
    mu = stats[8, :8] / n
    mean = stats[8, 9:] / n
    cov = stats[:8, :8] / n - np.outer(mu, mu)
    sd = np.sqrt(cov.diagonal().clip(1e-12))
    scaled = cov / np.outer(sd, sd)
    scaled.flat[::9] += CFG["ridge"]
    target = (stats[:8, 9:] / n - np.outer(mu, mean)) / sd[:, None]
    w = np.linalg.solve(scaled, target) / sd[:, None]
    return w, mean - mu @ w


def pieces(rows):
    for i in range(0, len(rows), CFG["evaluation_batch"]):
        yield rows[i : i + CFG["evaluation_batch"]]


def price_error(y, x, scale):
    def levels(r, g, u, l):
        c = r.cumsum(1)
        o = c - r + g
        return np.stack([o, np.maximum(o, c) + u, np.minimum(o, c) - l, c], -1)

    g, b, up, lo = x.transpose(2, 0, 1)
    r, h, u, l = y.transpose(2, 0, 1)
    diff = abs(levels(r, h, u, l) - levels(g + b, g, up, lo)) * scale[:, None, None]
    return np.column_stack(
        [
            diff.mean(1),
            diff.reshape(len(x), 4, 128, 4).mean((2, 3)),
            ((u < 0) | (l < 0)).mean(1),
            abs(h[:, 0]) * scale,
        ]
    )


def window_stats(r, v):
    s = direction(r)
    out = dict(far=s[:, :225], regions=s)
    if v is not None:
        out.update(
            profile=contrast(v),
            bands=np.stack([contrast(v[:, j : j + 256]) for j in (0, 128, 256)], 1),
        )
    return out


def stack(parts):
    return {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}


def learned(model, bars, p):
    q, w, b = coefficients(model)
    a, h = calibrate(model, bars, p, q)
    samples = dict(q=q, local=w, bias=b, ridge=a, offset=h)
    full = []
    alone = []
    replaced = []
    for rows in pieces(p["single"]):
        x = fields(bars, p, rows)
        z = encode(model, x)
        at = structure(z, q)
        y = direct(z, at, w, b)
        if "sample" not in samples:
            samples.update(sample=z[:8], decoded=y[:8], original=x[:8])
        r, g, u, l = y.transpose(2, 0, 1)
        scale = p["scale"][rows[:, 2]]
        full.append(
            dict(**window_stats(r, abs(r - g) + u + l), price=price_error(y, x, scale))
        )
        alone.append(window_stats(*(at @ a + h).transpose(2, 0, 1)))
        # Separate oracle intervention. It cannot enter primary metrics.
        z2 = z.copy()
        z2[:, :512] = rv(x)[0]
        fixed = direct(z2, at, w, b)
        rr, gg, uu, ll = fixed.transpose(2, 0, 1)
        replaced.append(
            dict(
                **window_stats(rr, abs(rr - gg) + uu + ll),
                price=price_error(fixed, x, scale),
            )
        )
    main, probe, forced = map(stack, (full, alone, replaced))
    views = {}
    for side, key in enumerate(("first", "second")):
        original = []
        inferred = []
        copied = []
        segments = [[], [], []]
        for rows in pieces(p["opposite"]):
            x = fields(bars, p, rows, side)
            for parity in (0, 1):
                subset = encode(model, x, parity)
                segments[parity].append(halves(structure(subset, q), parity))
            # Full-window comparisons never depend on the last parity visited.
            z = encode(model, x)
            at = structure(z, q)
            segments[2].append(halves(at, None))
            original.append(direction(z[:, :512]))
            inferred.append(direction((at @ a + h)[..., 0]))
            copied.append(direction(rv(x)[0].astype("<f2")))
        main[key], probe[key], forced[key] = map(
            np.concatenate, (original, inferred, copied)
        )
        for i in range(3):
            views[side, i] = np.concatenate(segments[i])
    return main, probe, forced, views, samples


def indices(x, ix):
    return x[np.arange(len(x))[:, None, None], ix[..., None] + np.arange(2)]


def rolling(x):
    # [batch,64,512,4]. Each start has its own first gap.
    windows = np.lib.stride_tricks.sliding_window_view(x, N, axis=1).swapaxes(-2, -1)
    windows = windows.copy()
    windows[:, :, 0, 0] = 0
    return windows.reshape(-1, N, 4)


ALL_POSITIONS = np.column_stack((PHASE, EDGE_IX))


def turn_values(bars, p, reader, with_edges=False):
    positions = ALL_POSITIONS if with_edges else PHASE
    turns = []
    for rows in pieces(p["turn"]):
        x = fields(bars, p, rows, n=575, offset=0)
        ix = np.tile(positions, (len(rows), 1))
        values = reader(rolling(x), ix)
        turns.append(
            values.reshape(len(rows), 64, positions.shape[1], 2, *values.shape[3:])
        )
    return np.concatenate(turns)


def events(bars, p, reader):
    packed = turn_values(bars, p, reader, True)
    result = {"turn": packed[:, :, :7], "edge": packed[:, :, 7:]}
    for key in ("pair", "pulse"):
        blocks = []
        if key == "pulse":
            xx, pos, _ = synthetic()
        else:
            pos = p["where"]
        for i in range(0, len(pos), CFG["evaluation_batch"]):
            sl = slice(i, i + CFG["evaluation_batch"])
            x = xx[sl] if key == "pulse" else pair_question(p, bars, p["pairs"][sl])
            windows = pair_inputs(x)
            ix = (np.repeat(pos[sl], 2)[:, None] - OBS[None, :]).reshape(-1, 1)
            result_part = reader(windows, ix)
            blocks.append(
                result_part.reshape(-1, 2, len(OBS), 2, *result_part.shape[3:])
            )
        result[key] = np.concatenate(blocks)
    return result


def read_events(model, x, ix):
    z = encode(model, x)
    return indices(z[:, :512], ix)


def fixed_price(bars, p):
    # Same byte reference, direct r,v half; low-pass r,v 256 float32
    # coefficients each; optional full return oracle only for address checks.
    q = np.cos(np.pi / N * (np.arange(N) + 0.5)[:, None] * np.arange(256)) / 16
    q[:, 0] /= np.sqrt(2)

    def low(x):
        return (x @ q).astype("<f4") @ q.T

    a = {"mix": {}, "half": {}, "oracle": {}}
    for side, key in ((0, "single"), (0, "first"), (1, "second")):
        parts = {k: [] for k in a}
        for rows in pieces(p["single" if key == "single" else "opposite"]):
            r, v = rv(fields(bars, p, rows, side))
            for name, m, n in [
                ("mix", low(r), low(v)),
                ("half", r.astype("<f2"), v.astype("<f2").astype("f8")),
                ("oracle", r.astype("<f4"), None),
            ]:
                parts[name].append(
                    window_stats(m, n) if key == "single" else {key: direction(m)}
                )
        for name, table in a.items():
            table.update(stack(parts[name]))

    def reader(x, ix):
        r = rv(x)[0]
        z = (r @ q).astype("<f4")
        # Requested positions only. Avoid reconstructing 512 values per query.
        if ix.shape[1] == ALL_POSITIONS.shape[1]:
            coarse = np.einsum(
                "ntd,tjkd->ntjk",
                z.reshape(-1, 64, 256),
                q[ALL_POSITIONS[..., None] + np.arange(2)],
            ).reshape(-1, ALL_POSITIONS.shape[1], 2)
        else:
            coarse = np.einsum("bd,bjkd->bjk", z, q[ix[..., None] + np.arange(2)])
        raw = indices(r, ix)
        return np.stack([coarse.astype("f4"), raw.astype("<f2"), raw.astype("<f4")], -1)

    # Collect three references with the same shifts/addresses.
    for k, v in events(bars, p, reader).items():
        for j, key in enumerate(a):
            a[key][k] = v[..., j].copy()
    return a
