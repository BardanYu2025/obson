import torch
from .series import candles, order_cases
from .identity import CFG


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


def run(model, x, decode=True):
    z = []
    y = []
    for a in x.split(CFG["eval_chunk"]):
        p = model.encode(a)
        assert torch.isfinite(p).all()
        z.append(p)
        if decode:
            q = model.decode(p.clone())[0]
            assert torch.isfinite(q).all()
            y.append(q)
    return torch.cat(z), torch.cat(y) if decode else None


def response(model, x, tick, z, y, where):
    rows = []
    for i in where:
        for k, sign in [(1, 1), (2, -1)]:
            edit = x.clone()
            edit[:, i, k] += sign * tick[:, 0]
            z2, y2 = run(model, edit)
            diff = (y2 - y) / tick[:, :, None]
            change = diff[:, i, k].clone() * sign
            diff[:, i, k] = 0
            spill = diff.abs().flatten(1).amax(1)
            gain = (z2 - z).norm(dim=1) / tick[:, 0]
            rows.append(torch.stack([change, spill, gain], 1))
    a, spill, gain = torch.cat(rows).unbind(1)
    hit = (a - 1).abs() < 0.5
    return dict(
        n=len(a),
        isolated=avg(hit & (spill < 0.5)),
        hit=avg(hit),
        median_response=a.median().item(),
        median_embedding_norm=gain.median().item(),
        spill=avg(spill >= 0.5),
        dead=avg(gain == 0),
    )


def cases(x):
    h = x[:, :256, 1].argmax(1)
    lower = x[:, :256, 2].argmin(1)
    return h, lower


def order(model):
    a = order_cases(CFG["order_fit_seed"], CFG["calibration"])
    b = order_cases(CFG["order_test_seed"], CFG["examples"])
    z, _ = run(model, a, False)
    v, y = run(model, b)
    z = z[:, 2:].double()
    v = v[:, 2:].double()
    target = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64)
    label = target.repeat(len(z) // 4)
    z0 = z - z.mean(0)
    gram = z0 @ z0.T
    coeff = torch.linalg.solve(
        gram + 0.01 * gram.diag().mean() * torch.eye(len(z), dtype=z.dtype), label
    )
    w = z0.T @ coeff
    score = (v - z.mean(0)) @ w
    valid = score.reshape(-1, 4) * target > 0
    high, low = cases(b)
    assert torch.equal((high < low).reshape(-1, 4), (target > 0).expand(len(b) // 4, 4))
    ph, pl = cases(y)
    contrast = (v.reshape(-1, 4, v.size(1)) * target[None, :, None]).sum(1).norm(dim=1)
    movement = (v[0::4] - v[1::4]).norm(dim=1) + (v[2::4] - v[3::4]).norm(dim=1)
    return dict(
        direct=avg(valid),
        direct_complete=int(valid.all(1).sum()),
        interaction=(contrast / movement.clamp_min(1e-20)).median().item(),
        decoded=avg((ph < pl) == (high < low)),
        positions=avg((ph == high) & (pl == low)),
        decoded_complete=int(((ph == high) & (pl == low)).reshape(-1, 4).all(1).sum()),
    )


@torch.no_grad()
def metrics(model):
    x, tick = candles(
        torch.Generator().manual_seed(CFG["natural_seed"]), CFG["examples"], 512
    )
    out = {}
    for n in (16, 128, 512):
        a = x[:, -n:].clone()
        a = a - a[:, :1, :1]
        z, y = run(model, a)
        out[str(n)] = dict(
            price=price(a, y, tick), tail=response(model, a, tick, z, y, [-2, -1])
        )
        if n == 512:
            out[str(n)]["by_tick"] = {}
            for step in (0.5, 1.0, 2.0):
                sel = tick[:, 0] == step
                out[str(n)]["by_tick"][str(step)] = dict(
                    windows=int(sel.sum()), price=price(a[sel], y[sel], tick[sel])
                )
            out[str(n)]["past"] = response(model, a, tick, z, y, [0, 94, 255, 383])
    return out
