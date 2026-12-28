import numpy as np
import torch
from checks import ensure


def cp(x):
    return x.detach().double().numpy()


def ratio(x, y):
    return float(x.double().square().sum() / y.double().square().sum().clamp_min(1e-24))


def stats(x):
    return [float(x.mean()), float(x[:, :8].mean()), float(x[:, -8:].mean())]


def turns(v):
    d = torch.sign(v[:, 1:, 3] - v[:, :-1, 3])
    return d[:, :-1] * (d[:, :-1] * d[:, 1:] < 0)


def score_price(y, q):
    err = (y - q).abs()
    ok = err.amax(2) < 0.5
    a, b = turns(q), turns(y.round())
    mask = a != 0
    return dict(
        mae=stats(err),
        joint=stats(ok.float()),
        exact_windows=float(ok.all(1).float().mean()),
        worst=float(ok.float().mean(0).min()),
        recall=float((a[mask] == b[mask]).float().mean()),
        false=float((b[~mask] != 0).float().mean()),
    )


def probe(train, test, y, t):
    # Single fixed linear fit for all 16 columns; tie=0 is a valid third value in regression.
    train, test, y, t = map(cp, (train, test, y, t))
    xmean = train.mean(0)
    train = train - xmean
    gram = train.T @ train
    avg = y.mean(0)
    fit = np.linalg.solve(
        gram + np.eye(len(gram)) * np.trace(gram) * 0.001 / len(gram),
        train.T @ (y - avg).reshape(len(y), -1),
    )
    logit = ((test - xmean) @ fit).reshape(t.shape) + avg
    decision = np.sign(logit)
    yes, no = t > 0, t < 0
    ba = float(((decision[yes] > 0).mean() + (decision[no] < 0).mean()) / 2)

    def board(g):
        f = g.astype(np.int64)
        return (f * f.transpose(0, 2, 1)).sum((1, 2)) // 2

    flip = yes.astype(np.int64) @ no.transpose(0, 2, 1)
    correct = (yes & (decision > 0)).astype(np.int64) @ (no & (decision < 0)).transpose(
        0, 2, 1
    )
    count = board(flip)
    mask = count > 0
    ensure(bool(mask.any()), "no boards")
    return dict(
        balanced=ba,
        board_all=float((board(correct)[mask] / count[mask]).mean()),
        boards=int(count.sum()),
        parents=int(mask.sum()),
        positive=int(yes.sum()),
        negative=int(no.sum()),
        ties=int((t == 0).sum()),
    )
