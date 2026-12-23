"""All readouts are independent-window functions at inference."""

import torch
from .identity import CFG


def score(pred, y, width):
    assert pred.shape == y.shape and torch.isfinite(pred).all()
    margin = pred.double() * y.double()
    good = (margin > 1e-8).view(-1, width)
    all_ok = good.all(1)
    return dict(
        single=good.double().mean().item(),
        complete=all_ok.double().mean().item(),
        complete_count=int(all_ok.sum()),
        groups=len(all_ok),
        margin=margin.mean().item(),
        mse=float((pred.double() - y.double()).square().mean()),
        pass_bits="".join(map(str, all_ok.int().tolist())),
    )


def probes(u, v, y, t, w, quadratic):
    # Same ridge, centering, and label budget. Never center on paired evaluation rows.
    u, v, y = u.double(), v.double(), y.double()
    a = u.mean(0)
    u, v = u - a, v - a
    k = u @ u.T
    d = k.diag().mean()
    assert d > 0 and y.mean() == 0
    k = k / d
    h = (v @ u.T) / d
    result = {}
    for name, g, j in [("linear", k, h)] + (
        [("quadratic", k + k.square(), h + h.square())] if quadratic else []
    ):
        alpha = torch.linalg.solve(
            g + torch.eye(len(g), dtype=g.dtype) * (CFG["ridge"] * g.diag().mean()), y
        )
        result[name] = score(j @ alpha, t, w)
    if w == 4:
        p, r, s, last = v.view(-1, 4, v.shape[1]).unbind(1)
        # Matched-factor decomposition for diagnosis only. Not an input to any probe.
        A = (p - r + s - last) / 4
        B = (p + r - s - last) / 4
        C = (p - r - s + last) / 4
        norms = torch.stack([x.square().sum(1).mean().sqrt() for x in (A, B, C)])
        total = norms.norm()
        if total == 0:
            result.update(interaction_fraction=None, interaction_consistency=None)
            return result
        result["interaction_fraction"] = float(norms[2] / total)
        result["interaction_consistency"] = float(
            C.mean(0).norm() / norms[2].clamp_min(1e-14)
        )
    return result
