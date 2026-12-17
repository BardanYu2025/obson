"""Only a byte-roundtripped state and position are available to the probes."""

import torch
import numpy as np
from .stream import pair

AT = np.array([159, 223, 287, 351, 415])
TIMES = np.array([0, 1, 2, 15, 16, 31, 32, 33, 47, 48, 63, 64])
ADJ = np.where(np.diff(TIMES) == 1)[0]
INTERIOR = ADJ[ADJ != 0]


def observations(seed, n):
    x, _b, _s = pair(np.random.default_rng(seed), n, True, length=576)
    return torch.tensor(x, dtype=torch.float32)


def window(x, j, layout):
    start = j if layout == "fixed" or j == 0 else 64
    # Omit all not-yet-closed bars; pad only inside the encoder.
    w = x[:, start : 512 + j].clone()
    w[:, 0, 0] = 0
    offset = start if layout == "left" else j
    return w, AT - offset


def event(a, b):
    return np.where(a * b < 0, np.sign(a), 0).astype("i1")


def fact(x):
    a = x.numpy()
    r = a[..., 0] + a[..., 1]
    v = abs(a[..., 1]) + a[..., 2] + a[..., 3]
    return r, v


def ask(r, v, i):
    s = r.cumsum(-1)
    u = v.cumsum(-1)
    return dict(
        turn=event(r[:, i], r[:, i + 1]),
        move=np.sign(s[:, i] - s[:, i - 31]).astype("i1"),
        size=np.sign(
            u[:, i[1]] - u[:, i[1] - 47] - u[:, i[3]] + u[:, i[3] - 47]
        ).astype("i1"),
        impulse=r[:, i] - r[:, i + 1],
    )


def challenge(x):
    # Two histories differ only in the order of a pulse. The cumulative change after it is identical.
    pos = AT[np.arange(len(x)) % len(AT)]
    amp = 2 * np.sqrt(np.mean(fact(x[:, 64:513])[0] ** 2, 1))
    z = x.numpy().copy()
    rows = np.arange(len(x))
    for k in (0, 1):
        z[rows, pos + k, 0] = 0
        z[rows, pos + k, 1] = amp * (1 - 2 * k)
    neg = z.copy()
    for k in (0, 1):
        neg[rows, pos + k, 1] *= -1
    return torch.from_numpy(np.concatenate([z, neg]))


def pack(x):
    a = x.detach().contiguous().numpy()
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape).copy()


@torch.inference_mode()
def states(model, x, j, layout, mode):
    w, ix = window(x, j, layout)
    return np.concatenate(
        [pack(model.encode(b, mode, layout == "left")) for b in w.split(24)]
    ), ix


def support_y(x, j, layout):
    w, _ = window(x, j, layout)
    start = 512 - w.size(1) if layout == "right" else 0
    # 64..416 always valid in the padded grid, across both alignments and all times.
    return np.concatenate([a[:, 64 - start : 417 - start] for a in fact(w)], 1)


def pca(code):
    mu = code.mean(0, dtype="float64")
    x = code - mu
    basis = np.linalg.eigh(x.T @ x)[1][:, -(code.shape[1] // 4) :]
    return mu, basis


def project(z, compression):
    if compression is None:
        return z
    u, b = compression
    v = ((z - u) @ b).astype("float32")
    return np.frombuffer(v.tobytes(), dtype=v.dtype).reshape(v.shape).copy()


class Reader:
    def __init__(self, z, y):
        self.mu = z.mean(0, dtype=np.float64)
        self.sig = z.std(0, dtype=np.float64).clip(1e-6)
        self.x = (z - self.mu) / self.sig
        self.bias = y.mean(0, dtype=np.float64)
        target = y - self.bias
        n, d = z.shape
        self.linear = np.linalg.solve(
            self.x.T @ self.x + 0.03 * n * np.eye(d), self.x.T @ target
        )
        self.dual = np.linalg.solve(
            self.kernel(self.x) + 0.03 * n / d * np.eye(n), target
        )

    def kernel(self, x):
        k = x @ self.x.T / x.shape[1]
        return k + 0.5 * k**2

    def apply(self, z):
        a = (z - self.mu) / self.sig
        return {
            "linear": a @ self.linear + self.bias,
            "quadratic": self.kernel(a) @ self.dual + self.bias,
        }


@torch.inference_mode()
def read(model, mode, z, ix, fit, compress):
    zz = project(z, compress)
    pred = fit.apply(zz)
    if compress is not None:
        u, b = compress
        zz = (zz @ b.T + u).astype("float32")
    y = pack(model.decode(torch.from_numpy(zz), mode))
    # Own output stores signed change, gap, and two wicks. No truth or hidden states.
    out = {
        "direct": ask(
            y[:, :, 0], abs(y[:, :, 0] - y[:, :, 1]) + y[:, :, 2] + y[:, :, 3], ix
        )
    }
    for name, t in pred.items():
        if not np.isfinite(t).all():
            raise ArithmeticError("probe")
        a, b = np.split(t, 2, axis=1)
        out[name] = ask(a, b, ix - 64)
    return out


def fixed48(x, j, layout):
    w, ix = window(x, j, layout)
    r, v = fact(w)
    # Fixed projection preserved as a reference of matched length. 96 scalars overall.
    h = w.size(1)
    q = np.cos(np.pi * (np.arange(h) + 0.5)[:, None] * np.arange(48) / h) * np.sqrt(
        2 / h
    )
    q[:, 0] /= 2**0.5
    return ask(r @ q @ q.T, v @ q @ q.T, ix)


def examine(model, mode, layout, cal, x, extra):
    calz, caly = [], []
    assert len(cal) % len(TIMES) == 0
    for piece, j in zip(cal.chunk(len(TIMES)), TIMES, strict=True):
        calz.append(states(model, piece, j, layout, mode)[0])
        caly.append(support_y(piece, j, layout))
    z = np.concatenate(calz)
    y = np.concatenate(caly)
    transforms = {"live": None}
    if extra:
        transforms["pca"] = pca(z)
    fits = {k: Reader(project(z, m), y) for k, m in transforms.items()}
    data = {}

    def push(k, t):
        data.setdefault(k, []).append(t)

    for j in TIMES:
        serial, ix = states(model, x, j, layout, mode)
        for name, m in transforms.items():
            ans = read(model, mode, serial, ix, fits[name], m)
            for h, b in ans.items():
                for key in ("turn", "move", "size"):
                    push(name + "_" + h + "_" + key, b[key])
        if j in (32, 33):
            cf = challenge(x)
            zz, ix = states(model, cf, j, layout, mode)
            for name, m in transforms.items():
                ans = read(model, mode, zz, ix, fits[name], m)
                for h, b in ans.items():
                    hit = b["turn"][
                        np.arange(len(cf)), np.arange(len(cf)) % len(x) % len(AT)
                    ]
                    push(name + "_" + h + "_cf", hit.reshape(2, len(x)).T)
                    addr = np.arange(len(cf)) % len(x) % len(AT)
                    gap = b["impulse"][np.arange(len(cf)), addr].reshape(2, len(x))
                    target = ask(*fact(cf), AT)["impulse"][
                        np.arange(len(cf)), addr
                    ].reshape(2, len(x))
                    push(
                        name + "_" + h + "_response",
                        (gap[0] - gap[1]) / (target[0] - target[1]),
                    )
    return {k: np.stack(v, 1) for k, v in data.items()}


def reference(x):
    truth = ask(*fact(x), AT)
    out = {k: truth[k] for k in ("turn", "move", "size")}
    for align in ("fixed", "left", "right"):
        preds = [fixed48(x, j, align) for j in TIMES]
        for key in out.copy():
            if key in ("turn", "move", "size"):
                out[align + "_" + key] = np.stack([a[key] for a in preds], 1)
    return out


def count(y, p, intervals):
    intervals = np.asarray(intervals)
    a = p[:, intervals]
    b = p[:, intervals + 1]
    t = np.broadcast_to(y[:, None, :], a.shape)

    def total(v):
        return v.sum((1, 2))

    return np.stack(
        [
            np.stack(
                [
                    total(t == c),
                    total((a == c) | (b == c)),
                    total((a == c) & (b == c) & (t == c)),
                ],
                1,
            )
            for c in (1, -1)
        ],
        1,
    )


def f1(count):
    truth, claim, both = np.moveaxis(count, -1, 0)
    return np.mean(2 * both / np.maximum(truth + claim, 1), -1)


def stats(ref, table, k):
    pred = table[k + "_turn"]
    y = ref["turn"]

    def value(t):
        return float(f1(count(y, pred, t).sum(0)))

    out = dict(
        interior=value(INTERIOR),
        reset=value([0]),
        flipped=float((pred[:, INTERIOR] != pred[:, INTERIOR + 1]).mean()),
        wrong=float(f1(count(np.roll(y, 1, axis=0), pred, INTERIOR).sum(0))),
        events=count(y, pred, INTERIOR).sum(0).tolist(),
    )
    for key in ("size", "move"):
        out[key] = float((table[k + "_" + key] == ref[key][:, None]).mean())
    if k + "_cf" in table:
        c = table[k + "_cf"]
        out["counterfactual"] = float(
            np.all(c == np.array([1, -1]), axis=(1, 2)).mean()
        )
        out["response"] = float(np.median(table[k + "_response"]))
        out["single_cf"] = float((c == np.array([1, -1])).mean())
    return out


def compare(files, truth):
    results = {}

    def bootstrap(a):
        pick = np.random.default_rng(5007).integers(0, len(a), size=(4000, len(a)))
        return np.r_[f1(a.sum(0)), f1(a[pick].sum(1))]

    for mode, data in files.items():
        results[mode] = dict()
        for key in data:
            if key.endswith("_turn"):
                k = key[:-5]
                results[mode][k] = stats(truth, data, k)
    for i, j in [
        ("left", "right"),
        ("left", "fixed"),
        ("right", "fixed"),
        ("left", "narrow"),
    ]:
        key = "native_live_direct_turn"
        d = bootstrap(count(truth["turn"], files[i][key], INTERIOR)) - bootstrap(
            count(truth["turn"], files[j][key], INTERIOR)
        )
        results[i + "-" + j] = [
            float(d[0]),
            *np.quantile(d[1:], [0.005, 0.995]).tolist(),
        ]
    return results
