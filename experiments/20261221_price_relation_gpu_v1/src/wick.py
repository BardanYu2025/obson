"""One historical wick is trimmed to its candle body. Nothing else changes."""

import numpy as np
import torch
from .data import gather
from .measure import fit, apply
from .transport import encode, decode


def twins(q, a, lower=False):
    i, t, s, at, _, _ = torch.as_tensor(a, device=q.device).T
    idx = torch.arange(len(i), device=q.device)
    x = gather(q, i, t)[2 * idx + s]
    changed = x.clone()
    gap_to_close = x[idx, at, 1] - x[idx, at, 0]
    h = (-gap_to_close if lower else gap_to_close).clamp_min(0)
    col = 3 if lower else 2
    assert (h < x[idx, at, col]).all()
    changed[idx, at, col] = h
    return torch.stack([x, changed], 1).flatten(0, 1), at.repeat_interleave(2)


@torch.no_grad()
def trace(net, q, at):
    info = {}
    m, _ = net.context(q, True, inspect=info)
    base = 12 * m @ net.P.T
    z = net(q, True)
    assert torch.equal(z[:, :511, 1] - q[:, :511, 1], base.clamp(-256, 256).round())
    # Transport over every diagnostic sample is verified by integer round trip.
    stored = np.stack([decode(encode(v)) for v in z.cpu().numpy().astype("i8")])
    z2 = torch.tensor(stored, device=q.device).float()
    inverse = net.recover(z2, True)
    assert torch.equal(z, z2) and torch.equal(inverse, q)
    ind = torch.arange(len(q), device=q.device)

    def pick(v):
        return v[ind, at]

    # Only this bar changes in preaggregation arrays. Do not hand its index to the end reader.
    groups = dict(
        source=pick(q),
        input=torch.cat((pick(info["key"]), pick(info["value_input"])), 1),
        logits=pick(info["keys"]),
        weighted_input=torch.cat((pick(info["weights"]), pick(info["values"])), 1),
        totals=torch.cat((info["totals"], info["norm"]), 2),
        pooled=info["pooled"],
        pooled_grid=info["rounded_pool"],
        hidden=info["hidden"],
        context=m,
        raw_write=base,
        clipped=base.clamp(-256, 256),
        integer_write=z2[:, :511, 1] - q[:, :511, 1],
        stored_gaps=z2[:, :511, 1],
        projection=net.read(z2),
        inverse=pick(inverse),
    )
    return {k: v.reshape(len(q) // 2, 2, -1).cpu().numpy() for k, v in groups.items()}


def features(net, q, a, lower):
    parts = [
        trace(net, *twins(q, a[i : i + 128], lower)) for i in range(0, len(a), 128)
    ]
    return {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}


def compact(v):
    # Exact collision rates are computed BEFORE this lossy diagnostic projection.
    d = v.shape[-1]
    if d <= 32:
        return v
    rng = np.random.default_rng(d + 501)
    return v @ (rng.choice([-1.0, 1.0], (d, 32)) / np.sqrt(d))


def diagnose(net, cq, dq, cal, dev, lower=False):
    ca = features(net, cq, cal, lower)
    ev = features(net, dq, dev, lower)
    report = {}
    proof = {}
    lost = np.zeros(len(dev), bool)
    for key, v in ev.items():
        a, x = compact(ca[key]), compact(v)
        collision = (v[:, 0] == v[:, 1]).all(1)
        # Key logits alone omit the value path. The inverse is an independent read of the entire record.
        newly = None
        if key not in ("logits", "inverse"):
            assert not (lost & ~collision).any(), (
                key,
                "false first-collision attribution",
            )
            newly = int((~lost & collision).sum())
            lost |= collision
        model = fit(a, cal[:, 4:], 3)
        guess = apply(x, model).argmax(-1)
        correct = guess == dev[:, 4:]
        report[key] = dict(
            equal=int(collision.sum()),
            first_equal=newly,
            total=len(v),
            macro=float(np.mean([correct[dev[:, 4:] == i].mean() for i in range(3)])),
            real=float(correct[:, 0].mean()),
            trimmed=float(correct[:, 1].mean()),
            both=float(correct.all(1).mean()),
            change=float((guess[:, 0] != guess[:, 1]).mean()),
        )
        proof[key] = np.column_stack((collision, guess)).astype("i1")
        proof[key + "_coeff"] = model
    return report, proof
