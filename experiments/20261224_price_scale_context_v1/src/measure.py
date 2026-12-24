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
    z = z[:, 3:].double()
    v = v[:, 3:].double()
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


def market_like(model, x, tick):
    z, y = run(model, x)
    return dict(price=price(x, y, tick), tail=response(model, x, tick, z, y, [-2, -1]))


def ask(model, x):
    z, y = run(model, x)
    # The stored scale converts a dimensionless affine answer to log bp.
    return model.predict(z) * z[:, 2:3], z[:, 2], y


def follow(model, n):
    from .series import events, crosses
    from .net import label

    b = CFG["examples"]
    x = events(torch.Generator().manual_seed(CFG["event_eval_seed"] + n), 4 * b, n)
    pred, _, y = ask(model, x)
    target = label(x)

    def ratio(z):
        err = (z - target).abs().mean(0) / target.abs().mean(0)
        return err.tolist()

    out = dict(affine=ratio(pred), decode_then_find=ratio(label(y)))
    for low, side in enumerate(("high", "low")):
        v = crosses(n, low)
        t = label(v)[:, low].reshape(-1, 4)
        p, s, y = ask(model, v)
        assert torch.equal(s.reshape(-1, 4), s[::4, None].expand(-1, 4))
        assert torch.equal(t, t[:, :1] * t.new_tensor([[1.0, -1.0, -1.0, 1.0]]))

        def compare(q):
            r = q[:, low].reshape(-1, 4) / t
            return dict(
                error=avg((r - 1).abs()),
                correct=avg(r > 0),
                all_four=int((r > 0).all(1).sum()),
                precise_four=int(((r - 1).abs() < 0.5).all(1).sum()),
                signed_interaction=avg(r),
            )

        out[side] = dict(affine=compare(p), decoded=compare(label(y)))
    return out


@torch.no_grad()
def metrics(model):
    from .series import scaled_windows

    x, tick = candles(
        torch.Generator().manual_seed(CFG["bridge_seed"]), CFG["examples"], 512
    )
    out = {}
    for n in (16, 128, 512):
        a = x[:, -n:]
        a = a - a[:, :1, :1]
        out[str(n)] = market_like(model, a, tick)
        if n == 512:
            z, y = run(model, a)
            out[str(n)]["past"] = response(model, a, tick, z, y, [0, 94, 255, 383])
            from .net import label

            addr = torch.stack([a[:, :-1, 1].argmax(1), a[:, :-1, 2].argmin(1)], 1)
            close = a[:, :, 3].gather(1, addr)
            truth = label(a)

            def ticks(pred):
                return ((pred - truth).abs() / tick).mean(0).tolist()

            out["walk"] = dict(
                current_close=ticks(close),
                mean_close=ticks(a[:, :, 3].mean(1, keepdim=True)),
                affine=ticks(model.predict(z) * z[:, 2:3]),
                decoded=ticks(label(y)),
            )
    a, local = scaled_windows()
    z, y = run(model, a)
    scales = {}
    ones = torch.ones_like(tick)
    for k in (0.25, 1.0, 4.0):
        u, p = run(model, a * k)
        scales[str(k)] = dict(
            price=price(a * k, p, ones * k),
            max_content=float((z[:, 3:] - u[:, 3:]).abs().max()),
            max_price=float((y - p / k).abs().max()),
        )
    _, p = run(model, local)
    out["scales"] = scales
    out["compressed_tail"] = price(local[:, 384:], p[:, 384:], ones * 0.25)
    out["same_tail"] = price(a[:, 384:], y[:, 384:], ones)
    out["pre_tail_drift"] = avg((p[:, :384] - y[:, :384]).abs())
    out["order"] = order(model)
    out["follow"] = {str(n): follow(model, n) for n in (16, 64, 512)}
    return out
