import torch


def avg(a):
    return a.double().mean().item()


def wicks(x):
    o, h, lower, c = x.unbind(-1)
    return torch.stack([h - torch.maximum(o, c), torch.minimum(o, c) - lower], 2)


def turns(x):
    d = x[:, :, 3].diff(dim=1)
    return (d[:, :-1] > 0).int() * (d[:, 1:] < 0) - (d[:, :-1] < 0).int() * (
        d[:, 1:] > 0
    )


def price(x, y, tick):
    err = (y - x).abs() / tick[:, :, None]
    hits = err.amax(2) < 0.5
    w = wicks(x) / tick[:, :, None]
    q = wicks(y) / tick[:, :, None]
    t = turns(x)
    pred = turns(y)
    assert (q >= 0).all()
    return dict(
        mae_ticks=avg(err),
        p95_ticks=torch.quantile(err.flatten(), 0.95).item(),
        four=avg(hits),
        first=avg(hits[:, 0]),
        early=avg(hits[:, : x.size(1) // 4]),
        recent=avg(hits[:, -x.size(1) // 4 :]),
        zero_n=int((w == 0).sum()),
        one_n=int((w == 1).sum()),
        exact_zero=avg(q[w == 0] == 0),
        fake=avg(q[w == 0] >= 0.5),
        one=avg((q[w == 1] - 1).abs() < 0.5),
        wide=avg((q[w > 1] - w[w > 1]).abs() < 0.5),
        turn_recall=avg(pred[t != 0] == t[t != 0]),
        turn_false=avg(pred[t == 0] != 0),
        edge_mae=avg((y[:, :, 3].diff(dim=1) - x[:, :, 3].diff(dim=1)).abs() / tick),
        bias_zero=avg(q[w == 0]),
        bias_one=avg(q[w == 1] - 1),
    )
