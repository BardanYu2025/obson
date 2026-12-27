"""Fit two directions per source once, from adjacent calibration comparisons only."""

import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from .identity import CFG, atomic
from .inference import batch, device, matrices
from .readout import LEARNED, features, audit
from .model import relative

MID = slice(CFG["fit_begin"], CFG["fit_end"])
D = MID.stop - MID.start - 1


def labels(q, dev):
    diff = np.diff(q[:, MID, 1:3], axis=1)
    return torch.tensor(np.sign(diff).reshape(-1, 2), dtype=torch.float64, device=dev)


def vectors(x):
    v = x[:, MID].double().diff(dim=1).reshape(-1, x.size(-1))
    return F.normalize(v, dim=1)


def raw_x(q, dev):
    return relative(
        torch.as_tensor(np.ascontiguousarray(q), device=dev, dtype=torch.float64),
        torch.full((len(q),), 512, device=dev, dtype=torch.long),
    )[0]


def fit(x, y):
    if (
        x.requires_grad
        or y.requires_grad
        or x.dtype != torch.float64
        or y.shape != (len(x), 2)
    ):
        raise ValueError("only detached double calibration pairs")
    if not ((y == 1).any(0) & (y == -1).any(0)).all() or not (y.abs() <= 1).all():
        raise ValueError("missing contrast")
    w = torch.zeros(
        x.size(1), 2, dtype=torch.float64, device=x.device, requires_grad=True
    )
    opt = torch.optim.LBFGS(
        [w],
        max_iter=CFG["iterations"],
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-10,
        tolerance_change=1e-13,
    )
    mask = y.ne(0)

    def closure():
        opt.zero_grad(set_to_none=True)
        obj = F.softplus(-(x @ w) * y)[mask].mean() + CFG["l2"] * w.square().sum()
        obj.backward()
        return obj

    opt.step(closure)
    value = closure().detach().item()
    grad = float(w.grad.norm())
    if (
        not np.isfinite(value)
        or not np.isfinite(grad)
        or (w.detach().norm(dim=0) == 0).any()
    ):
        raise FloatingPointError("nonfinite or zero readout")
    info = dict(
        loss=value,
        gradient=grad,
        converged=grad <= CFG["max_gradient"],
        iterations=int(opt.state[w]["n_iter"]),
        constraints=mask.sum(0).tolist(),
        positive=y.gt(0).sum(0).tolist(),
        parameters=w.numel(),
    )
    return w.detach(), info


def save_heads(path, weights):
    with atomic(path) as tmp:
        with tmp.open("wb") as f:
            np.savez(f, **{k: w.detach().cpu().numpy() for k, w in weights.items()})
    got = load_heads(path, next(iter(weights.values())).device, tuple(weights))
    for k in weights:
        torch.testing.assert_close(weights[k], got[k], rtol=0, atol=0)
    return got


def load_heads(path, dev, names=LEARNED):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(names):
            raise ValueError("unexpected probes")
        out = {k: torch.from_numpy(f[k]).to(dev) for k in names}
    for k, v in out.items():
        if (
            v.dtype != torch.float64
            or v.shape != (4 if k == "raw" else 512, 2)
            or not torch.isfinite(v).all()
        ):
            raise ValueError(k)
    return out


def learn(net, zero, panel, folder):
    dev = device(net)
    rows = panel.fit_rows
    assert len(rows) == CFG["fit_windows"]
    # Allocate bounded detached FP64 calibration matrices. No development input.
    x = {
        k: torch.empty((len(rows) * D, 512), device=dev, dtype=torch.float64)
        for k in LEARNED
    }
    from . import heldout
    from .standalone import payload

    live, start = [], []
    y = []
    for s in batch(len(rows)):
        q, _ = panel.arrays(rows[s])
        view, _, z, fresh = features(net, zero, q)
        live.append(payload(z))
        start.append(payload(fresh))
        y.append(labels(q, dev))
        if s.start == 0:
            sample = z[:4].copy()
        for k in LEARNED:
            x[k][s.start * D : (s.start + len(q)) * D] = vectors(view[k])
        del view
    y = torch.cat(y)
    print("Calibration rows", len(rows), "adjacent pairs", len(y), flush=True)
    w, stats = {}, {}
    for k in LEARNED:
        w[k], stats[k] = fit(x.pop(k), y)
        print(k, stats[k], flush=True)
    restored = save_heads(folder / "heads.npz", w)

    return dict(
        fits=stats,
        external=heldout.learn(
            panel, folder, np.concatenate(live), np.concatenate(start)
        ),
        adjoint=audit(sample, matrices(net), restored["unpack"]),
        labels_sha256=hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest(),
    )
