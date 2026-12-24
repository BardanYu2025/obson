"""Endpoint diagnostics only. One window goes into each record."""

import torch
from .tape import walk, quartet, questions, scale, response, TRAIN, NEW


def order(x):
    u, d = x[..., 1].argmax(1), x[..., 2].argmin(1)
    return (d - u).sign().float()


def balanced(p, y):
    return sum(float(((p.sign() == k) & (y == k)).sum() / (y == k).sum()) for k in (-1, 1)) / 2


def turns(x):
    d = x[..., 3].diff(dim=1)
    return (d[:, :-1] * d[:, 1:] < 0) * d[:, :-1].sign()


def opanel():
    g = torch.Generator().manual_seed(7612)
    return walk(1024, g), walk(1024, g), quartet(512, g, True)


def fit(x, y):
    # Same fixed relative trace penalty, unpenalized intercept, train-only centering.
    x, y = x.double(), y.double()
    xm, ym = x.mean(0), y.mean(0)
    x = x - xm
    gram = x.T @ x
    w = torch.linalg.solve(
        gram + torch.eye(len(gram), dtype=gram.dtype) * (0.001 * gram.diag().mean()), x.T @ (y - ym)
    )
    return lambda z: ((z.double() - xm) @ w + ym).float()


@torch.no_grad()
def capture(model, x):
    n = x / scale(x)[:, None, None]
    z = torch.cat([model.record(u, s) for u, s in zip(n.split(48), scale(x).split(48))])
    # Standalone CPU FP32 buffer, no other encoder activations.
    z = (
        torch.frombuffer(bytearray(z.numpy().tobytes()), dtype=torch.float32)
        .clone()
        .reshape(len(x), -1)
    )
    y = torch.cat([model.restore(u) for u in z.split(48)])
    return n, z[:, 3:], y


def question_mse(x, y):
    return (x - y).square().mean(-1)


def probe(zz, truth, length):
    train, test, q = zz
    g = fit(train, truth[0])
    one = g(test)
    quartet_answer = g(q).reshape(length, 4, -1)
    return one, quartet_answer


def delta_quality(p, y):
    # Keep exact ties in the denominator. A scalar mean guess has zero contrast.
    pred, true = response(p), response(y)
    err = question_mse(pred, true)
    size = true.square().mean(1)
    return err, size


@torch.no_grad()
def evaluate(model):
    model.eval()
    tr, te, q = opanel()
    flat = q.flatten(0, 1)
    train, test, qq = [capture(model, x) for x in (tr, te, flat)]
    X, Z, Y = zip(train, test, qq)
    trx, tx, qx = X
    trc, tc, qc = Z
    y = Y[1]
    truth = [questions(u, NEW) for u in X]
    order_tr = order(tr)
    usable = order_tr != 0
    ot = order(te)
    stats = {"order_support": [(ot == i).sum().item() for i in (-1, 1)]}
    arrays = {}
    for key, vec in (("state", Z), ("raw", [x.flatten(1) for x in X])):
        one, panel = probe(vec, truth, len(q))
        err = question_mse(one, truth[1])
        de, sz = delta_quality(panel, truth[2].view_as(panel))
        assert sz.sum() > 0
        val = fit(vec[0][usable], order_tr[usable, None])(vec[1]).squeeze(-1)
        stats[key] = {
            "new_mse": err.mean().item(),
            "new_joint": (de.sum() / sz.sum()).item(),
            "order": balanced(val, ot),
        }
        arrays[key + "_new"] = err
        arrays[key + "_joint"] = de
    arrays["joint_power"] = sz
    stats["joint_parents"] = (sz > 0).sum().item()
    stats["joint_power"] = sz.mean().item()
    adj = questions(Y[2], NEW) / scale(flat)[:, None]
    d, _ = delta_quality(adj.view_as(panel), truth[2].view_as(panel))
    stats["decoded_joint"] = (d.sum() / sz.sum()).item()
    stats["decoded_order"] = balanced(order(y), ot)
    stats["decoded_new_mse"] = (
        question_mse(questions(y, NEW) / scale(te)[:, None], truth[1]).mean().item()
    )
    # Original questions, including an independent population of matched interventions.
    hold = quartet(256, torch.Generator().manual_seed(7613))
    hx, hc, _ = capture(model, hold.flatten(0, 1))
    hat = model.aux(hc).reshape(len(hold), 4, -1)
    gold = questions(hx, TRAIN).reshape_as(hat)
    hd, hs = delta_quality(hat, gold)
    assert hs.sum() > 0
    stats["trained_joint"] = (hd.sum() / hs.sum()).item()
    stats["trained_mse"] = question_mse(model.aux(tc), questions(tx, TRAIN)).mean().item()
    stats["aux_norm"] = model.aux.weight.norm().item()
    stats["mean_content_norm"] = tc.norm(dim=1).mean().item()
    # Off-grid interaction by a fresh direct linear read from state, trained on other quartets.
    a = quartet(1024, torch.Generator().manual_seed(7614), True)
    ax, ac, _ = capture(model, a.flatten(0, 1))
    direct = fit(ac, questions(ax, NEW))(qc).reshape_as(panel)
    d, _ = delta_quality(direct, truth[2].view_as(panel))
    stats["matched_calibration_joint"] = (d.sum() / sz.sum()).item()
    err = (y - te).abs()
    stats["quote"] = (err.amax(-1) < 0.5).float().mean().item()
    stats["mae"] = err.mean().item()
    stats["old_mae"] = err[:, :4].mean().item()
    stats["recent_mae"] = err[:, -4:].mean().item()
    # Freeze the price grid (one simulated tick). Report both continuous and rounded behavior.
    for suffix, read in (("", y.round()), ("_continuous", y)):
        t, p = turns(te), turns(read)
        good = ((t != 0) & (t == p)).sum()
        stats["recall" + suffix] = (good / (t != 0).sum()).item()
        stats["false" + suffix] = (((p != 0) & (p != t)).float().mean()).item()
    change = []
    for pos in (0, -1):
        for field, amount in ((1, 1), (2, -1)):
            modified = te.clone()
            modified[:, pos, field] += amount
            _, _, dy = capture(model, modified)
            dif = (dy - y) - (modified - te)
            hit = dif[:, pos, field].abs()
            dif[:, pos, field] = 0
            bleed = dif.abs().flatten(1).amax(1)
            change.append(
                [
                    hit.mean().item(),
                    bleed.mean().item(),
                    ((hit < 0.5) & (bleed < 0.5)).float().mean().item(),
                ]
            )
    stats["wick"] = change
    assert torch.isfinite(torch.tensor([v for v in stats.values() if isinstance(v, float)])).all()
    return stats, arrays
