"""Every returned term is a contribution to ONE logical 16-parent update."""

import numpy as np
import torch
from torch.nn import functional as F

from .common import DESIGN
from .model import scale_view
from .prices import inputs, targets
from .topics import SCALES, describe


def intervals(rng):
    # zero-based inclusive. No label or price is used to construct questions.
    result = [(512 - n, 511) for n in SCALES]
    for lo, hi in ((4, 16), (16, 64), (64, 256), (256, 512)):
        for _ in range(2):
            while True:
                n = int(rng.integers(lo, hi))
                i = int(rng.integers(513 - n))
                if (i, i + n - 1) not in result:
                    break
            result.append((i, i + n - 1))
    return result


def batch(m, rows, step, device):
    raw = np.stack([m.get(a, 513) for a in rows])
    per = np.array([m.runs[i][2] for i, j in rows] * 2)
    v = np.concatenate((raw[:, :512], raw[:, 1:]))
    return view(v, per, step, device)


def view(v, per, step, device):
    y = targets(v["value"][:, :, :4])
    scope = np.stack([describe(y[:, -n:, 0]) for n in SCALES], 1)
    rng = np.random.default_rng([step, 12379])
    ranges = np.array([intervals(rng) for _ in v])
    a, b = ranges.transpose(2, 0, 1)
    mid = (a + b) // 2
    left = np.stack((a, mid), 2)
    right = np.stack((mid + 1, b), 2)
    single = np.concatenate((ranges, left, right), axis=1)
    addr = np.concatenate(
        (
            np.pad(single + 1, ((0, 0), (0, 0), (0, 2))),
            np.concatenate((left, right), axis=-1) + 1,
        ),
        axis=1,
    )
    kind = np.broadcast_to(np.repeat([0, 1, 1, 2], 12), addr.shape[:2]).copy()
    return {
        k: torch.as_tensor(v, device=device)
        for k, v in dict(
            x=inputs(v, per),
            time=v["time"].copy().astype("i8"),
            period=per,
            truth=y.astype("f4"),
            path=y[:, :, 0].copy(),
            direct=scope.astype("f4"),
            questions=addr,
            kind=kind,
        ).items()
    }


def avg(x):
    return x.flatten(1).mean(1)


def smooth(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")


def masked(x, valid):
    return (x * valid).sum(-1) / valid.sum(-1).clamp_min(1)


def weighted(seq, k):
    return sum(x * w for x, w in zip(seq, DESIGN[k], strict=True))


def direct(pred, target):
    b = len(pred)
    y = pred[..., :21].reshape(b, 4, 7, 3)
    ref = target[..., :21].reshape_as(y)
    mag = pred.new_tensor([1.0, 1.0, 4.0])
    loss = smooth((y - ref) * mag).mean(-1)
    u, v, w = y[..., [1, 3, 5], :].unbind(-1)
    a, d, k = y[..., [2, 4, 6], :].unbind(-1)
    merged = torch.stack((u + a, v + d, w + k + u * d - v * a), -1)
    combine = smooth((merged - y[:, :, :3]) * mag).mean((-1, -2))
    tiers = (loss[:, :, 0] + loss[:, :, 1:3].mean(-1) + loss[:, :, 3:].mean(-1)) / 3
    valid = target[..., 21] > 0
    strength = smooth(pred[..., 21:] - target[..., 21:]).mean((-1, -2))
    return 0.5 * masked(tiers, valid) + 0.2 * masked(combine, valid) + 0.3 * strength


def pair_nll(logits, values, valid):
    # Normalize over ordered (i,j) exactly in O(T). A tied start is legal for
    # an end iff it is an equal record high since the last strict record.
    a, b = (logits.double().clamp(-12, 12).exp() * valid.unsqueeze(-2)).unbind(-2)
    den = (a.cumsum(-1) * b).sum(-1)
    high = values.masked_fill(~valid, -torch.inf).cummax(-1).values
    new = high > F.pad(high[..., :-1], (1, 0), value=-torch.inf)
    offsets = (
        (new.long() * torch.arange(values.shape[-1], device=values.device))
        .cummax(-1)
        .values
    )
    cum = (a * (values == high)).cumsum(-1)
    within = cum - F.pad(cum, (1, 0)).gather(-1, offsets)
    drop = (high - values).masked_fill(~valid, -torch.inf)
    peak = drop.amax(-1, keepdim=True)
    ends = (drop - peak).abs() < 1.0e-9
    mass = (within * b * ends).sum(-1)
    return torch.where(
        peak.squeeze(-1) > 0, den.log() - mass.clamp_min(1e-30).log(), 0.0
    ).float()


def question_loss(out, path, addr):
    values, loc, cmp = out
    a, b = (addr[:, :36, :2] - 1).unbind(-1)
    idx = torch.arange(path.size(-1), device=path.device)
    mask = (idx >= a[..., None]) & (idx <= b[..., None])
    p = path[:, None, :]
    x = p.masked_fill(~mask, -torch.inf)
    y = p.masked_fill(~mask, torch.inf)
    hi = x.amax(-1)
    lo = y.amin(-1)
    dd = (x.cummax(-1).values - p).masked_fill(~mask, -torch.inf).amax(-1)
    rally = (p - y.cummin(-1).values).masked_fill(~mask, -torch.inf).amax(-1)
    r = p.diff(dim=-1) * mask[:, :, 1:] * mask[:, :, :-1]
    up = r.clamp_min(0).sum(-1)
    down = (-r).clamp_min(0).sum(-1)
    ref = torch.stack(
        (
            up - down,
            hi,
            lo,
            hi - lo,
            up,
            down,
            up + down,
            r.square().sum(-1).sqrt(),
            dd,
            rally,
        ),
        -1,
    )
    unit = values.new_tensor([50, 100, 100, 100, 300, 300, 600, 60, 60, 60])
    facts = values * unit
    # Intervals have different scales. Preserve the signs of net and both levels.
    numeric = avg(smooth((facts - ref.float()) / unit))
    rel = torch.stack(
        (dd[:, 12:24] - dd[:, 24:], ref[:, 12:24, 7] - ref[:, 24:, 7]), -1
    ).float()
    relation = avg(smooth(cmp - rel / 60))
    pred = loc[:, :, :2].masked_fill(~mask[:, :12, None, :], -torch.inf)
    ties = torch.stack((p == hi[:, :12, None], p == lo[:, :12, None]), -2)
    extremes = -torch.logsumexp(
        pred.log_softmax(-1).masked_fill(~ties, -torch.inf), dim=-1
    )
    draw = pair_nll(loc[:, :, 2:], p.expand(-1, 12, -1), mask[:, :12])
    location = (avg(extremes) + masked(draw, dd[:, :12] > 0)) / 2
    parent, left, right = facts.chunk(3, 1)
    # Drawdown across two disjoint children can also start in the left one
    # and end in the right one. All terms are predictions.
    goal = torch.maximum(
        torch.maximum(left[..., 8], right[..., 8]), left[..., 1] - right[..., 2]
    )
    consistency = avg(smooth((parent[..., 8] - goal) / 60))
    return 0.8 * numeric + 0.2 * relation, location, consistency, facts


def local(y):
    x, b, u, d = y.unbind(-1)
    return torch.stack((b, u, d, x - b - F.pad(x[:, :-1], (1, 0))), -1)


def prices(out, y):
    f, level, r = out
    x = f[..., 0]
    t = y[..., 0]
    diff = x.diff(dim=1)
    change = t.diff(dim=1)
    candle = smooth((local(f) - local(y)) / 3.0)
    single = (candle[:, :, :3].mean(-2).sum(-1) + candle[:, 1:, 3].mean(-1)) / 4
    path = (avg(smooth((level - t) / 50)) + avg(smooth((x - t) / 50))) / 2
    edge = (
        avg(smooth((r - F.pad(change, (1, 0)) - F.pad(t[:, :1], (0, 511))) / 5))
        + avg(smooth((diff - change) / 5))
    ) / 2
    spans = (
        sum(
            avg(smooth((x[:, k:] - x[:, :-k] - t[:, k:] + t[:, :-k]) / (5 * k**0.5)))
            for k in (4, 16, 64, 256)
        )
        / 4
    )
    a, b = change[:, :-1], change[:, 1:]
    peak = (a > 0.5) & (b < -0.5)
    valley = (a < -0.5) & (b > 0.5)
    legs = smooth((diff - change) / 5)
    legs = (legs[:, :-1] + legs[:, 1:]) / 2
    sets = [peak, valley, ~(peak | valley)]
    turns = sum(masked(legs, s) for s in sets) / sum(
        s.any(-1).float() for s in sets
    ).clamp_min(1)
    # Same timestamps, distinct first-open anchors. Only 510 edges have
    # the same preceding close. All 511 common bodies and wicks are comparable.
    p, q = local(f).chunk(2, 0)
    match = avg(smooth((p[:, 1:, :3] - q[:, :-1, :3]) / 3))
    d, e = diff.chunk(2, 0)
    common = 0.5 * (match + avg(smooth((d[:, 1:] - e[:, :-1]) / 5)))
    return weighted([single, path, edge, spans, turns, common.repeat(2)], "price")


def distances(z, meta):
    pairs = [[], []]
    for start, kind, scale in meta:
        q, p, n = scale_view(z[start : start + 3, 28 + scale]).unbind(0)
        if kind != 2:
            pairs[0].append(
                torch.stack([1 - (q[:192] * x[:192]).sum() for x in (p, n)])
            )
        if kind != 1:
            pairs[1].append(
                torch.stack(
                    [
                        torch.linalg.vector_norm(q[192:] - x[192:]) / 8
                        for x in ((n, p) if kind == 0 else (p, n))
                    ]
                )
            )
    return pairs


def losses(net, data, meta, temp):
    z = net.encoder(data["x"], data["time"], data["period"])
    price = net.decoder(z)
    query = net.questions(z, data["questions"], data["kind"])
    numeric, location, consistency, facts = question_loss(
        query, data["path"], data["questions"]
    )
    # Parent net = left + right + cross-boundary edge. No teacher price bypass.
    mid = data["questions"][:, 12:24, 1] - 1
    cross = price[0][..., 0].diff(dim=1).gather(1, mid)
    netchange = facts[:, :, 0]
    consistency = (
        consistency
        + avg(
            smooth(
                (netchange[:, :12] - netchange[:, 12:24] - netchange[:, 24:] - cross)
                / 50
            )
        )
    ) / 2
    s = weighted(
        [direct(net.direct(z), data["direct"]), numeric, location, consistency],
        "structure",
    )
    r = prices(price, data["truth"])
    # Each relation family has exactly two comparisons in a logical batch.
    pool = distances(z, meta)
    g = z.new_zeros(())
    for k, rows in enumerate(pool):
        if rows:
            d = torch.stack(rows)
            g = (
                g
                + DESIGN["geometry"][k]
                * F.softplus((d[:, 0] - d[:, 1]) / temp[k]).sum()
                / 2
            )
    count = 2 * DESIGN["pairs_per_update"]
    return torch.stack((s.sum() / count, g, r.sum() / count)), pool


def partitions(size):
    if size not in (4, 8, 16):
        raise ValueError("Invalid parent microbatch")
    # Three indivisible triples. Keep all 16 parent IDs exactly once.
    if size == 16:
        return [list(range(16))]
    if size == 8:
        return [[0, 1, 2, 3, 4, 5, 9, 10], [6, 7, 8, 11, 12, 13, 14, 15]]
    return [[0, 1, 2, 9], [3, 4, 5, 10], [6, 7, 8, 11], [12, 13, 14, 15]]


def parts(data, meta, size):
    for group in partitions(size):
        ids = group + [i + 16 for i in group]
        submeta = [(group.index(i), k, s) for i, k, s in meta if i in group]
        yield {k: v[ids] for k, v in data.items()}, submeta
