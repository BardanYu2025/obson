"""Audit the FP16 record independently from any U readout."""

import numpy as np
import torch
from .identity import CFG
from .net import prices


def ensure_stable(h, decoded):
    if len(h) % 2 or h.shape[1:] != (512, 4) or h.shape != decoded.shape:
        raise ValueError("expected adjacent pairs of complete windows")
    a, b = h.chunk(2)
    x, y = decoded.chunk(2)
    if not torch.equal(a[:, 6:], b[:, 5:-1]) or not torch.equal(x[:, 10:], y[:, 9:-1]):
        raise ValueError("Shifted historical content changed on identical support")


def turns(x):
    delta = np.diff(x, axis=1)
    a, b = delta[:, :-1], delta[:, 1:]
    return ((a > 0.5) & (b < -0.5)).astype(int) - ((a < -0.5) & (b > 0.5)).astype(int)


def errors(q, local, output, recovered):
    # One record per parent. Current window price from only the saved H plus its own open anchor.
    if not np.isfinite(output).all() or not np.isfinite(recovered).all():
        raise ArithmeticError("invalid reconstruction")
    first, last = np.split(output.astype(float), 2)
    raw = q[:, 1:]
    truth = np.log(raw / raw[:, :1, :1]) * 1e4
    anchor = 1e4 * np.log(q[:, 1:2, 0:1] / q[:, :1, 0:1])
    diff = abs(last - truth)
    true_steps = np.diff(truth[:, :, 3], axis=1)
    est_steps = np.diff(last[:, :, 3], axis=1)
    local_err = abs(recovered.astype(float) - local.astype(float))[len(q) :]
    t = turns(truth[:, :, 3])
    v = turns(last[:, :, 3])
    result = dict(
        four=diff.mean(1),
        q90=np.quantile(diff, 0.9, axis=(1, 2)),
        first=diff[:, 0],
        last=diff[:, -1],
        regions=np.stack(
            [
                diff[:, sl].mean(1)
                for sl in [slice(0, 256), slice(256, 448), slice(448, None)]
            ],
            1,
        ),
        gap=local_err[:, 1:, 0].mean(1),
        body_wicks=local_err[:, :, 1:].mean(1),
        latest_step=abs(est_steps[:, -1] - true_steps[:, -1]),
        change=abs(est_steps - true_steps).mean(1),
        overlap=abs(first[:, 1:] - last[:, :-1] - anchor).mean((1, 2)),
        quote_mae=abs(np.exp(last / 1e4) * raw[:, :1, :1] - raw).mean(1),
    )
    for label, k in [("peak", 1), ("valley", -1)]:
        result[label] = np.stack(
            [(t == k).sum(1), (v == k).sum(1), ((v == k) & (t == k)).sum(1)], 1
        )
    if not all(np.isfinite(r).all() for r in result.values()):
        raise ArithmeticError("price overflow")
    return result


def summarize(rows, period, products):
    m = {
        k: np.asarray(v).mean(0).tolist()
        for k, v in rows.items()
        if k not in ("peak", "valley", "quote_mae")
    }
    m["quote_mae_by_product"] = {
        str(product): rows["quote_mae"][products == product].mean(0).tolist()
        for product in np.unique(products)
    }
    limits = CFG["price"][str(period)]
    gates = dict(
        average=max(m["four"]) <= limits["level"],
        boundaries=max([*m["first"], *m["last"], *np.ravel(m["regions"])])
        <= 2 * limits["level"],
        change=max(m["latest_step"], m["change"]) <= limits["step"],
        parts=max([m["gap"], *m["body_wicks"]]) <= limits["part"],
        overlap=m["overlap"] <= limits["overlap"],
    )
    for label in ("peak", "valley"):
        total, called, hits = map(int, rows[label].sum(0))
        m[label] = dict(
            count=total,
            predicted=called,
            correct=hits,
            recall=hits / max(1, total),
            precision=hits / max(1, called),
        )
        gates[label] = (
            total >= 64
            and min(m[label]["precision"], m[label]["recall"]) >= limits["turn"]
        )
    return dict(
        metrics=m,
        conditions={k: bool(v) for k, v in gates.items()},
        passed=bool(all(gates.values())),
    )


@torch.inference_mode()
def read_state(model, t, x):
    h, s, _ = model.encode(t, x)
    stored_h = h.to(torch.float16)
    stored_u = s.to(torch.float16)
    if not torch.isfinite(stored_u).all() or not torch.isfinite(stored_h).all():
        raise ArithmeticError("state overflow")
    decoded = model.record.inverse(stored_h.float())
    ensure_stable(stored_h, decoded)
    return stored_h, stored_u, decoded, prices(decoded)


def baseline(t):
    decoded = t.half().float()
    return decoded, prices(decoded)
