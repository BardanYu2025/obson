"""All states are computed on separate 512-bar windows. No fit on development."""

import numpy as np
import torch

from .data import paired, windows
from .extrema import edges, snapshot
from .identity import CFG
from .net import prices


def slots(phase):
    cut = edges(512, phase)
    where = cut[:-1, None] + np.arange(7)
    # One extra all-zero row represents padding, not a bar from the next group.
    return np.where(where < cut[1:, None], where, 512)


def cells(x, p):
    padded = np.pad(x, ((0, 0), (0, 1), (0, 0)))
    return padded[:, slots(p)].reshape(len(x), 128, 224)


def device_inputs(model, q):
    device = next(model.parameters()).device
    obs, local = windows(q)
    return torch.from_numpy(local).to(device), torch.from_numpy(obs).to(device)


def batches(n):
    for start in range(0, n, CFG["batch"]):
        yield slice(start, min(n, start + CFG["batch"]))


@torch.inference_mode()
def fit_basis(model, bars, train):
    # Unlabelled PCA. Fit one basis per frozen network, for both tasks and all times.
    total = 0
    sums = np.zeros(224)
    gram = np.zeros((224, 224))
    for sl in batches(len(train["ix"])):
        q = bars["x"][train["ix"][sl, None] + np.arange(512), :4]
        x = model.encode(*device_inputs(model, q))[2].cpu().numpy()
        for p in range(4):
            group = x[train["phase"][sl] == p]
            if len(group):
                y = cells(group, p).reshape(-1, 224).astype("f8")
                sums += y.sum(0)
                gram += y.T @ y
                total += len(y)
    center = sums / total
    vals, vecs = np.linalg.eigh(gram / total - np.outer(center, center))
    axes = vecs[:, [-1, -2]].copy()
    axes *= np.sign(axes[np.abs(axes).argmax(0), np.arange(2)])
    if not np.isfinite(vals).all() or vals[-2] <= 0:
        raise ValueError("PCA rank")
    return center, axes


def address(x, phase, basis):
    center, axes = basis
    f = np.empty((len(x), 128, 2), dtype="f4")
    for p in range(4):
        use = phase == p
        if use.any():
            f[use] = (cells(x[use], p) - center) @ axes
    return f


def extrema(q, phase, start, field):
    # A missing location, or a quantization tie, explicitly abstains.
    out = np.zeros(len(q), dtype=np.int8)
    payload = np.empty((len(q), 128, 2), dtype="<u2")
    for p in range(4):
        use = phase == p
        if not use.any():
            continue
        z = snapshot(np.rint(q[use] * 10000).astype("i8"), p)
        payload[use] = z
        packed = z[:, :, field - 1].astype("i8")
        pos = (packed & 7) + edges(512, p)[:-1]
        codes = packed >> 3
        a, b = [np.where(pos == t, codes, -1).max(1) for t in [start, start + 1]]
        out[use] = np.where((a >= 0) & (b >= 0), np.sign(a - b), 0)
    return out, payload


def equal_pairs(a):
    x = a.reshape(len(a) // 2, 2, -1)
    return np.all(x[:, 0] == x[:, 1], axis=-1)


def numpy(t):
    return t.detach().cpu().numpy()


@torch.inference_mode()
def extract(model, q, phase, basis, end, field):
    # Interleave originals and interventions. No paired data enter a feature calculation.
    count = len(q)
    q = q.reshape(count * 2, 512, 4)
    phase = np.repeat((phase + end) % 4, 2)
    h, u, x, u32, h32 = model.encode(*device_inputs(model, q), capture=True)
    decoded = prices(model.record.inverse(h.half().float()))
    x = numpy(x)
    projected = address(x, phase, basis)
    if u.shape[1:] != (8, 32) or projected.shape[1:] != (128, 2):
        raise ValueError("state shape")
    states = {
        "H": numpy(h.half()),
        "U": numpy(u.half()),
        "X": x,
        "PCA": projected.astype("f2"),
        "U_before": numpy(u32),
        "H_before": numpy(h32),
        "PCA_before": projected,
    }
    if (
        not all(np.isfinite(v).all() for v in states.values())
        or not torch.isfinite(decoded).all()
    ):
        raise FloatingPointError("bad state")
    same = {k: equal_pairs(a) for k, a in states.items()}
    if end == CFG["expired"]:
        if not equal_pairs(q).all() or not all(a.all() for a in same.values()):
            raise ValueError("Expired intervention remains visible")
        return {"expired": same["U"]}
    i = CFG["positions"][0] - 1 - (end - 512)
    j = i + CFG["shift"]
    alt, packed = extrema(q, phase, i, field)
    same["extrema"] = equal_pairs(packed)
    same["close"] = equal_pairs(q[:, :, 3])
    if not same["close"].all():
        raise ValueError("Close path changed")
    out = {f"equal_{k}": v for k, v in same.items()}
    out["table"] = np.stack([packed >> 3, packed & 7], axis=-1).reshape(count, 2, -1)
    for key in ("H", "X"):
        for name, t in [(key, i), (key + "_offset", j)]:
            out[name] = states[key][:, t : t + 2].reshape(count, 2, -1).copy()
        out["equal_" + key + "_rows"] = np.all(
            out[key][:, 0] == out[key][:, 1], axis=-1
        )
        if not np.array_equal(out[key + "_offset"][:, 0], out[key + "_offset"][:, 1]):
            raise ValueError("Address +32 leaked intervention")
    for key in ("U", "PCA", "U_before", "PCA_before"):
        out[key] = states[key].reshape(count, 2, 256)
    for key, val in [("raw", q), ("decoded", numpy(decoded))]:
        out[key] = np.sign(val[:, i, field] - val[:, i + 1, field]).reshape(count, 2)
    out["extrema"] = alt.reshape(count, 2)
    out["close"] = np.where(q[:, i, 3] > q[:, i + 1, 3], 1, -1).reshape(count, 2)
    return out


def collect(model, bars, cohort, basis, end, field):
    rows = []
    for sl in batches(len(cohort["ix"])):
        pair = paired(bars, cohort["ix"][sl], end, field)
        rows.append(extract(model, pair, cohort["phase"][sl], basis, end, field))
    return {name: np.concatenate([r[name] for r in rows]) for name in rows[0]}
