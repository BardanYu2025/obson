"""Natural single-window first. Crossed observations and intervention panels are secondary."""

import numpy as np
import torch
from .data import gather
from .train import change_target, same_new_bar, opposite
from .safeguards import regress
from .attention import timeline
from .identity import CFG
from .measure import readers, apply, metrics, detail, distributions, blocks, interval
from .transport import lengths, symbols
from .wick import diagnose
from .questions import WICK_GROUPS


def windows(q, j, n):
    row = torch.arange(j, j + n, device=q.device).repeat_interleave(224)
    t = torch.arange(224, device=q.device).repeat(n)
    return gather(q, row, t)


def context_interval(err, design):
    ix, w = design
    table = np.zeros((w.shape[1], 2))
    np.add.at(table, ix, err)
    a, b = (w @ table).T
    if (b <= 0).any():
        raise ValueError("no identifiable background interaction")
    return interval((1 - a / b)[:, None])[0]


def reduce_price(net, x, z, r, context=False):
    neutral = x.clone()
    neutral[:, -1] = 0
    zero = net.read(net(neutral, True))
    delta = net.delta(r - zero)
    y = torch.asinh(x[:, -1] / 150)
    target = (
        torch.asinh(timeline(x).float() / 800)
        .reshape(len(x), 16, 32, 4)
        .mean(2)
        .flatten(1)
    )
    pred = net.path(r)
    assert torch.equal(net.recover(z, True), x)
    errors = torch.stack(
        [
            (delta - y).square().mean(),
            y.square().mean(),
            (pred - target).square().mean(),
            target.square().mean(),
        ]
    )

    if not context:
        return errors
    swap = x.clone()
    swap[:, -1] = opposite(x[:, -1])
    cross = net.read(net(swap, True))
    pred = net.change(same_new_bar(r, zero, cross))
    target = change_target(x)
    return errors, torch.stack(
        ((pred - target).square().mean(1), target.square().mean(1)), 1
    )


@torch.no_grad()
def project(net, q, check_price):
    records = []
    errors = []
    sizes = []
    contexts = []
    for j in range(0, len(q), CFG["eval_pairs"]):
        n = min(CFG["eval_pairs"], len(q) - j)
        x = windows(q, j, n)
        z = net(x, True)
        r = net.read(z)
        if check_price:
            ordinary, context = reduce_price(net, x, z, r, True)
            errors.append(ordinary * n)
            contexts.append(context.double().reshape(n, 448, 2).mean(1))
            # Exact terminal lengths. Separate analytic size bound for all windows.
            a = z.reshape(n, 224, 2, 512, 4)[:, -1].reshape(-1, 512, 4)
            sizes.append(lengths(symbols(a.cpu().numpy()))[0])
        records.append(r.reshape(n, 224, 2, 32).cpu().numpy())
    proof = {}
    if check_price:
        d, u, p, v = (torch.stack(errors).sum(0) / len(q)).tolist()
        length = np.concatenate(sizes)
        proof = dict(
            context_pairs=torch.cat(contexts).cpu().tolist(),
            delta=d,
            delta_zero=u,
            path=p,
            path_zero=v,
            terminal_bytes=float(length.mean()),
            max_bytes=int(length.max()),
            terminal_over=float((length > 3072).mean()),
            ok=d < u and p < v and bool(length.mean() <= 3072),
        )
    return np.concatenate(records), proof


@torch.no_grad()
def fixed(q, kind):
    if kind == "time":
        # Every full window has precisely the same ordinal offsets.
        return np.ones((len(q), 224, 2, 1), "f4")
    chunks = []
    for j in range(0, len(q), CFG["eval_pairs"]):
        n = min(CFG["eval_pairs"], len(q) - j)
        x = windows(q, j, n)
        if kind == "last":
            r = torch.asinh(x[:, -1] / 150)
        elif kind == "size":
            r = x[:, :, 0].abs().reshape(-1, 32, 16).mean(-1)
        else:
            p = timeline(x).float()
            if kind == "segments":
                r = p[:, :, [1, 3]].reshape(-1, 16, 32, 2).mean(2).flatten(1)
            elif kind == "relative":
                # Same 32-coordinate budget. No learned attention.
                y = p[:, :, [1, 2]] - p[:, -1:, 3:]
                r = (y / (125 + y.abs())).reshape(-1, 16, 32, 2).mean(2).flatten(1)
            else:
                raise ValueError(kind)
        chunks.append(r.reshape(n, 224, 2, -1).cpu().numpy())
    return np.concatenate(chunks)


def read_scores(cal, dev, xa, xb):
    coeff = readers(xa, cal)
    pred = [apply(xb, r) for r in coeff]
    scores = metrics(pred, dev)
    report = detail(scores, dev, pred)
    report["estimate"] = interval(distributions(scores, blocks(dev)))
    return coeff, scores, report


def baselines(cal, dev, cq, dq):
    out = {}
    for name in ("last", "time", "size", "segments", "relative"):
        print("Fixed reference", name, flush=True)
        out[name] = read_scores(cal, dev, fixed(cq, name), fixed(dq, name))
    return out


@torch.no_grad()
def cross(net, t, q, coeff):
    # Each natural and swapped pair is scored independently. Compare after scoring.
    rows = np.argwhere(t.cross != 0)
    values = []
    for j in range(0, len(rows), 96):
        a = rows[j : j + 96]
        i, k = a[:, :2].T
        x = gather(
            q, torch.tensor(i, device=q.device), torch.tensor(k, device=q.device)
        )
        alt = x.clone()
        alt[:, -1] = x[:, -1].reshape(-1, 2, 4).flip(1).flatten(0, 1)
        blank = x.clone()
        blank[:, -1] = 0
        r = net.read(net(torch.cat([x, alt, blank]), True)).double().cpu().numpy()
        f, g, b = np.split(r, 3)
        for side in range(2):
            if not (a[:, 2] == side).any():
                continue
            ix = a[:, 2] == side
            same = apply(f, coeff[side]).reshape(-1, 2, 3)[ix]
            other = apply(g, coeff[side]).reshape(-1, 2, 3)[ix]
            sign = t.cross[tuple(a[ix].T)]
            margin = (same[:, :, 1] - other[:, :, 1]).sum(1) * sign
            d = (apply(f - b, coeff[side]) - apply(g - b, coeff[side])).reshape(
                -1, 2, 3
            )[ix, :, 1].sum(1) * sign
            assert np.allclose(margin, d, atol=1.0e-8, rtol=1.0e-8)
            correct = np.concatenate(
                [
                    (same.argmax(-1) == 1) == (sign[:, None] > 0),
                    (other.argmax(-1) == 1) == (sign[:, None] < 0),
                ],
                axis=1,
            )
            values.append(
                np.column_stack([a[ix], sign, margin, correct.mean(1), correct.all(1)])
            )
    if not values:
        return {}, np.zeros((0, 7))
    v = np.vstack(values)
    v = v[np.lexsort((v[:, 2], v[:, 1], v[:, 0]))]
    assert np.array_equal(v[:, :3], rows)
    ids = v[:, 0].astype(int)
    count = np.bincount(ids)

    def mean(z):
        m = count > 0
        return float((np.bincount(ids, weights=z)[m] / count[m]).mean())

    return dict(
        groups=len(v),
        parents=int((count > 0).sum()),
        rank=mean(0.5 + 0.5 * np.where(abs(v[:, 4]) < 1.0e-9, 0, np.sign(v[:, 4]))),
        one=mean(v[:, 5]),
        all_four=mean(v[:, 6]),
        scope="diagnostic_only",
    ), v


def evaluate(net, cq, dq, cal, dev):
    a, _ = project(net, cq, False)
    b, proof = project(net, dq, True)
    coeff, score, info = read_scores(cal, dev, a, b)
    for tag, sel in [("learned", slice(None, 30)), ("gap_only", slice(30, None))]:
        coef = readers(a[..., sel], cal)
        sub = metrics([apply(b[..., sel], c) for c in coef], dev)
        info[tag] = interval(distributions(sub, blocks(dev)))
    info["counterexamples"] = regress(net)
    pairs = np.asarray(proof.pop("context_pairs"))
    proof["context_interval"] = context_interval(pairs, blocks(dev))
    proof["context_ok"] = proof["context_interval"][1] > CFG["context_min_skill"]
    info["price"] = proof
    info["cross"], rows = cross(net, dev, dq, coeff)
    arrays = dict(cross=rows, context_pairs=pairs)
    for name, _, lower in WICK_GROUPS:
        info[name], evidence = diagnose(
            net, cq, dq, cal.wicks[name], dev.wicks[name], lower
        )
        arrays.update({name + "_" + k: v for k, v in evidence.items()})
    return coeff, score, info, arrays


@torch.no_grad()
def monitor(models, train):
    # Training data only. A fixed in-sample monitor, no model selection.
    x = windows(train, 0, 1)
    out = {}
    for k, net in models.items():
        z = net(x, True)
        r = net.read(z)
        out[k] = reduce_price(net, x, z, r).tolist()
    return out
