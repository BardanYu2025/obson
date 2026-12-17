"""Every evaluated window is a prefix at its own endpoint. Group all comparisons by parent."""

import numpy as np
import torch
from .stream import pair
from .targets import path, shifted

E = np.array([48, 113, 175, 237, 308, 362, 438, 499])
P = np.arange(64, 512, 64) - 1 + 31
PHASE = P[None, :] - np.arange(64)[:, None]


def event(a, b):
    # Positive means a peak, negative a trough. Ties do not count.
    return np.where(a * b < 0, np.sign(a), 0).astype("i1")


def cells(y, a, b):
    """Two consecutive observations must both agree with reality. A false alarm in either counts."""

    def total(x):
        return np.broadcast_to(x, a.shape).reshape(len(y), -1).sum(1)

    return np.stack(
        [
            np.stack(
                [
                    total(y == v),
                    total((a == v) | (b == v)),
                    total((y == v) & (a == v) & (b == v)),
                ],
                1,
            )
            for v in (1, -1)
        ],
        1,
    )


def score(c):
    t, p, m = np.moveaxis(c, -1, 0)
    return np.mean(2 * m / np.maximum(t + p, 1), -1)


def events(y, p):
    grid = y[:, None, :]
    return dict(
        main=cells(y, p[:, 31], p[:, 32]),
        seam=cells(y, p[:, 31], p[:, 31]),
        nearby=cells(y, p[:, 32], p[:, 32]),
        pair=cells(grid, p[:, :-1], p[:, 1:]),
        flips=(p[:, 1:] != p[:, :-1]).mean((1, 2)),
        phase=(p == grid).mean((0, 2)),
    )


def signed(x):
    return x[..., 0] + x[..., 1]


def history(seed, n, total):
    a, b, _ = pair(np.random.default_rng(seed), n, True, length=total)
    a[:, 0, 0] = b[:, 0, 0] = 0.0
    return torch.from_numpy(a).float(), torch.from_numpy(b).float()


def apply(x):
    # 48-number fixed baseline for the eight addresses.
    basis = np.cos(np.pi * (np.arange(512) + 0.5)[:, None] * np.arange(24) / 512)
    return np.concatenate(
        (signed(x) @ basis, (abs(x[..., 1]) + x[..., 2] + x[..., 3]) @ basis), 1
    )


def moves(x):
    y = x.cumsum(-1)
    return y[:, E] - y[:, E - 31]


def target(x):
    v = np.abs(x[..., 1]) + x[..., 2] + x[..., 3]
    return np.c_[moves(signed(x)), v[:, 33:80].mean(1) - v[:, 162:209].mean(1)]


def fit(x, y):
    x = x.astype("float64")
    u = x.mean(0)
    s = x.std(0).clip(1.0e-6)
    a = (x - u) / s
    w = np.linalg.solve(
        a.T @ a + len(a) * 0.03 * np.eye(x.shape[1]), a.T @ (y - y.mean(0))
    )
    return w / s[:, None], y.mean(0) - u @ (w / s[:, None])


def predict(z, coef):
    return z @ coef[0] + coef[1]


def sample():
    s, _ = history(217885, 1536, 512)
    v, w = history(217886, 768, 512)
    x, _ = history(217887, 512, 575)
    return s, v, w, x


def labels(x):
    r = signed(x)
    return event(r[:, P], r[:, P + 1])


def correct(a, b):
    return 0.5 + 0.5 * np.sign(a) * np.sign(b)


def fixed(group):
    s, a, b, x = [z.numpy() for z in group]
    # Same 48-number baseline and fresh linear probe. The price-only representation is separate.
    w = fit(apply(s), np.c_[signed(s), target(s)])
    tmat = np.cos(np.pi * (np.arange(512) + 0.5)[:, None] * np.arange(48) / 512)
    tmat[:, 0] /= np.sqrt(2)
    tmat /= 16.0
    direct = []
    learn = []
    for j, ix in enumerate(PHASE):
        z = x[:, j : j + 512, :].copy()
        z[:, 0, 0] = 0.0
        pred = signed(z) @ tmat @ tmat.T
        direct.append(event(pred[:, ix], pred[:, ix + 1]))
        pred = predict(apply(z), w)[:, :512]
        learn.append(event(pred[:, ix], pred[:, ix + 1]))
    y = labels(x)
    return dict(
        y=y,
        price=np.stack(direct, 1),
        probe=np.stack(learn, 1),
        fact=correct(target(a), predict(apply(a), w)[:, 512:]),
    )


def turn_for(seq):
    row = np.arange(64)[:, None]
    return event(seq[:, row, PHASE], seq[:, row, PHASE + 1])


@torch.no_grad()
def evaluate(net, arm, group, full):
    s, a, b, x = group

    def codes(t, stream=False):
        vs = []
        for sub in t.split(12 if stream else 32):
            z = net.encode(sub, arm, stream=stream).contiguous().numpy()
            vs.append(np.frombuffer(z.tobytes(), dtype=z.dtype).reshape(z.shape))
        return np.concatenate(vs)

    true = target(a.numpy())
    z = codes(a)
    r = net.decode(torch.from_numpy(z)).numpy()[..., 0]
    pred = moves(r)
    op = true[:, :8] * moves(signed(b.numpy())) < 0
    z64 = codes(x, True)
    u = net.own(torch.from_numpy(z64)).numpy()[..., ::4]
    out = dict(
        truth=labels(x.numpy()),
        decision=turn_for(u),
        direct=correct(true[:, :8], pred),
        conflict=op,
        minute=correct(signed(a.numpy()), r).mean(1),
    )
    # A single linear output for a new question about already saved states.
    if full:
        w = fit(codes(s), np.c_[signed(s.numpy()), target(s.numpy())])
        out.update(
            probe=correct(true, predict(z, w)[:, 512:]),
            other=turn_for(predict(z64, (w[0][:, :512], w[1][:512]))),
        )
        # Independent recomputation at three aligned positions (no shared state).
        for j in (0, 31, 63):
            check = codes(x[:24, j : j + 512])
            np.testing.assert_allclose(check, z64[:24, j], atol=0.00025, rtol=0.0001)
    return out


def stats(y, p):
    a = events(y, p)
    v = {k: float(score(a[k].sum(0))) for k in ("main", "seam", "nearby", "pair")}
    v["flip"] = float(a["flips"].mean())
    v["counts"] = a["main"].sum(0).tolist()
    return v


def view(a):
    z = a["direct"]
    out = dict(
        read=stats(a["truth"], a["decision"]),
        far=float(z[:, :4].mean()),
        near=float(z[:, 4:].mean()),
        private=float(z[a["conflict"]].mean()),
        opp_n=int(a["conflict"].sum()),
        minute=float(a["minute"].mean()),
    )
    if "probe" in a:
        out.update(
            independent=stats(a["truth"], a["other"]),
            probe_far=float(a["probe"][:, :4].mean()),
            amplitude=float(a["probe"][:, 8].mean()),
        )
    return out


def compare(data):
    seq = {}
    for mode, a in data.items():
        c = events(a["truth"], a["decision"])
        # Draw identical sets of complete mothers in all arms and phases.
        pick = np.random.default_rng(18461).integers(
            0, len(a["truth"]), (4000, len(a["truth"]))
        )
        seq[mode] = {
            k: np.r_[score(c[k].sum(0)), score(c[k][pick].sum(1))]
            for k in ["main", "pair", "nearby", "seam"]
        }
        seq[mode]["neighbour_minus_join"] = seq[mode]["nearby"] - seq[mode]["seam"]
    out = {}
    for a, b in [
        ("edge", "base"),
        ("shift", "base"),
        ("both", "base"),
        ("both", "edge"),
        ("both", "shift"),
    ]:
        out[a + "-" + b] = {}
        for k in seq[a]:
            v = seq[a][k] - seq[b][k]
            out[a + "-" + b][k] = [
                float(v[0]),
                *np.quantile(v[1:], [0.005, 0.995]).tolist(),
            ]
    for key in seq:
        v = seq[key]["neighbour_minus_join"]
        out[key + "_neighbour_minus_join"] = [
            float(v[0]),
            *np.quantile(v[1:], [0.005, 0.995]).tolist(),
        ]
    return out


def price_cost():
    a = torch.zeros((511, 512), dtype=torch.double)
    i = torch.arange(511)
    a[i, i] = 0.25
    a[i, i + 1] = -0.25
    out = np.array(
        [
            [float(fn(y[None], torch.zeros_like(y[None]))) for y in a]
            for fn in [path, shifted]
        ]
    )
    np.testing.assert_allclose(out[0].max() / out[0].min(), 5.0, atol=1.0e-12)
    np.testing.assert_allclose(out[1], out[1, 0], atol=1.0e-12)
    return out
