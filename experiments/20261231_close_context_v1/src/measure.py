"""Synthetic diagnostics. Neither the auxiliary head nor the price decoder enters the downstream reader."""

import torch
from base import ensure
from paths import tape, raw
from refine import legal


def distances(x):
    return (x[:, :-1, 3] - x[:, -1:, 3]).abs()


def role(q):
    # Which part of the past spent more bars straddling the final close?
    p = q[:, -1:, 3]
    hit = ((q[:, :-1, 2] <= p) & (p <= q[:, :-1, 1])).double()
    return hit[:, :16].mean(-1) - hit[:, 16:].mean(-1)


def change(q):
    # Keep last 16 candles exactly. Reverse the order of the first 16 bodies
    # and their wick shapes, with every original interbar gap in place.
    part = q[:, :16]
    delta = part - part[:, :, :1]
    gap = part[:, 1:, 0] - part[:, :-1, 3]
    moved = delta.flip(1)
    opens = part[:, :1, 0] + torch.nn.functional.pad(
        (gap + moved[:, :-1, 3]).cumsum(1), (1, 0)
    )
    result = q.clone()
    result[:, :16] = opens[:, :, None] + moved
    ensure(
        legal(result).all()
        and result.min() > 0
        and torch.equal(q[:, 15, 3], result[:, 15, 3]),
        "edit",
    )
    return result


def squared(err):
    return err.square().mean().item()


def kernel_read(support, labels, query, degree):
    # Same mean, scalar feature scale, kernel bandwidth and ridge convention for all records.
    m = support.mean(0)
    x = support - m
    a = x.square().sum(-1).mean().sqrt().clamp_min(1e-10)
    x = x / a
    z = (query - m) / a

    def gram(u):
        k = u @ x.T
        return k if degree == 1 else (1 + k).square()

    k = gram(x)
    shrink = 0.05 * k.diagonal().mean()
    coeff = torch.linalg.solve(
        k + shrink * torch.eye(len(x), dtype=x.dtype), labels - labels.mean()
    )
    ans = labels.mean() + gram(z) @ coeff
    ensure(torch.isfinite(ans).all(), "read")
    return ans


def turns(c):
    a = c[:, 1:] - c[:, :-1]
    return ((a[:, 1:] * a[:, :-1] < 0) * a[:, :-1].sign()).int()


def price_stats(x, y):
    e = (y - x).abs()
    t = turns(x[..., 3])
    pred = turns(y[..., 3])
    hit = ((t != 0) & (t == pred)).sum()
    w = lambda p: torch.stack(
        (
            p[..., 1] - torch.maximum(p[..., 0], p[..., 3]),
            torch.minimum(p[..., 0], p[..., 3]) - p[..., 2],
        ),
        -1,
    )
    return dict(
        mae=e.mean().item(),
        old=e[:, :8].mean().item(),
        recent=e[:, -8:].mean().item(),
        wick=(w(y) - w(x)).abs().mean().item(),
        p99=torch.quantile(e, 0.99).item(),
        turn_recall=float(hit / (t != 0).sum()),
        false_turn=float(((t == 0) & (pred != 0)).sum() / (t == 0).sum()),
    )


def reads(v, labels, n):
    # Calibration, original test, altered test are in separate predetermined ranges.
    out = {}
    for size in [64, 512]:
        for degree in (1, 2):
            estimate = kernel_read(v[:size], labels[:size], v[512:], degree)
            err = estimate - labels[512:]
            natural, edited = err.split(n)
            cases = natural.square()
            delta = (edited - natural).square()
            out[f"{size}-{degree}"] = dict(
                mse=cases.mean().item(),
                returning=cases[2::4].mean().item(),
                change=delta.mean().item(),
                per_chart=cases.tolist() if size == 512 else [],
                per_change=delta.tolist() if size == 512 else [],
            )
    return out


def material():
    q = tape(1024, 923003)
    edit = change(q)
    a = torch.cat([tape(512, 923001), q, edit])
    return a, role(a)


@torch.no_grad()
def evaluate(net, head, arm, report_raw=False):
    q, labels = material()
    n = 1024
    x = raw(q)
    mats = net.joint.matrices()
    z = torch.cat([net.write(batch, mats)[0] for batch in x.split(128)])
    feature = torch.cat([net.joint.unpack(batch, mats) for batch in z.split(128)])
    h = feature[:, :-1] - feature[:, -1:]
    d = distances(x)
    v = head(h).squeeze(-1)
    fit = h[:512].flatten(0, 1).double()
    truth = d[:512].flatten().double()
    w = torch.linalg.lstsq(fit, truth, driver="gelsd").solution
    sel = slice(512, 512 + n)
    y = torch.cat([net.readback(batch, mats) for batch in z[sel].split(128)])

    def mae(t):
        return (t[sel] - d[sel]).abs().mean().item()

    calc = distances(y)
    near = h.double() @ w
    target = labels[sel]
    pred = role(y)
    stats = dict(
        price=price_stats(x[sel], y),
        distance=dict(
            trained=mae(v.abs() if arm == "O" else v),
            refit=mae(near),
            decoded=(calc - d[sel]).abs().mean().item(),
            returning=(near[sel][2::4] - d[sel][2::4]).abs().mean().item(),
        ),
        transfer=reads(z.double(), labels, n),
        decoded_role_mse=squared(pred - target),
        no_context_delta_mse=squared(labels[512 + n :] - target),
        not_static=int((labels[512 + n :] != target).sum()),
    )
    if report_raw:
        stats["relative"] = reads(x.flatten(1).double(), labels, n)
        stats["relative_exact"] = squared(role(x[sel]) - target)
    return stats
