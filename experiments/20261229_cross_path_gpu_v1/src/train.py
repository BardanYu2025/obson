"""One shared schedule, only the two invertible matrices and their biases receive gradients."""

import csv
import math
import numpy as np
import torch
from torch.nn import functional as F
from .writer import Axis, transform
from .identity import CFG, read, save, atomic, stamp, check
from .frozen import fingerprint

TOTAL = CFG["epochs"] * CFG["steps_per_epoch"]


def rate(i):
    assert 0 <= i < TOTAL
    return CFG["min_lr"] + 0.5 * (CFG["lr"] - CFG["min_lr"]) * (
        1 + math.cos(math.pi * i / (TOTAL - 1))
    )


def question(q):
    # [span,B,7,D] -> [span,kind,B,4,D]. Stored native query participates twice.
    return torch.stack([q[:, :, [0, 1, 2, 3]], q[:, :, [0, 4, 5, 6]]], 1)


def contrast(q):
    a, b, c, d = q.unbind(-2)
    return ((a - b) - (c - d)) / 4


def losses(z, target, mode):
    assert mode in CFG["modes"] and z.shape[2] == 8
    left = contrast(question(z))
    right = z[:, :, 7]
    if mode == "plain":
        left = z[:, :, 0].unsqueeze(1).expand_as(left)
    if mode == "mismatch":
        target = target.roll(1, -1)
    pred = left @ right.transpose(1, 2).unsqueeze(1)

    def norm(y):
        return F.normalize(y - y.mean(-1, keepdim=True), dim=-1, eps=1e-7)

    assert pred.shape == target.shape
    return 1 - (norm(pred) * norm(target)).sum(-1).mean(-1)


def project(x, p):
    mu, rms, mats = p
    # True single-precision storage even on the differentiable path.
    return transform((x.double() - mu) / rms, mats).float().double()


def fresh(initial, dev):
    m = Axis(initial["bias"].size(1), 0).to(dev)
    m.load_state_dict(initial, strict=True)
    return m, torch.optim.Adam(m.parameters(), lr=CFG["lr"], foreach=False)


def update(m, opt, norm, sample, mode, i):
    x, t = sample
    assert not x.requires_grad and not t.requires_grad
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = rate(i)
    z = project(x.flatten(0, 2), (*norm, m.matrices())).view_as(x)
    terms = losses(z, t, mode)
    loss = terms.mean()
    loss.backward()
    g = torch.stack([p.grad.double().norm() for p in m.parameters()])
    if not (torch.isfinite(loss) and torch.isfinite(g).all() and g.norm() > 0):
        raise FloatingPointError((mode, i, "invalid objective/gradient"))
    with torch.no_grad():
        before = [p.clone() for p in m.parameters()]
        opt.step()
        step = torch.stack(
            [
                (p - v).double().norm()
                for p, v in zip(m.parameters(), before, strict=True)
            ]
        )
        if not (torch.isfinite(step).all() and step.norm() > 0):
            raise FloatingPointError((mode, i, "invalid parameter movement"))
        return [
            rate(i),
            float(loss),
            *terms.flatten().tolist(),
            *g.tolist(),
            *step.tolist(),
        ]


@torch.no_grad()
def observe(m, norm, panels, mode):
    mats = (*norm, m.matrices())
    out = {}
    for name, batches in panels.items():
        values = []
        for x, t in batches:
            z = project(x.flatten(0, 2), mats).view_as(x)
            values.append(torch.stack([losses(z, t, "joint"), losses(z, t, mode)]))
        out[name] = torch.stack(values).mean(0).tolist()
    return out


def store(p, value):
    with atomic(p) as tmp:
        with tmp.open("wb") as f:
            torch.save(value, f)


def states(m, opt, step):
    assert len(opt.state) == 2 and all(
        v["step"].item() == step for v in opt.state.values()
    )
    return dict(weights=fingerprint(m), adam=fingerprint(opt.state_dict()))


def checkpoint(folder, identity, m, opt, norm, history, curve):
    n = len(history)
    path = folder / f"state-{(n // CFG['steps_per_epoch']) % 2}.pt"
    latest = folder / "latest.json"
    prev = read(latest) if latest.exists() else None
    data = dict(
        identity=identity,
        layer=m.state_dict(),
        optimizer=opt.state_dict(),
        norm=norm,
        history=history,
        curve=curve,
    )
    store(path, data)
    meta = dict(
        identity=identity,
        file=path.name,
        **stamp(path),
        step=n,
        norm=fingerprint(norm),
        **states(m, opt, n),
    )
    save(latest, meta)
    if (
        prev
        and prev["file"] != path.name
        and prev["file"] in ("state-0.pt", "state-1.pt")
    ):
        (folder / prev["file"]).unlink(missing_ok=True)
    return meta


def reload(folder, identity, m, opt, norm):
    meta = read(folder / "latest.json")
    assert meta["identity"] == identity and meta["file"] in ("state-0.pt", "state-1.pt")
    path = folder / meta["file"]
    check(path, meta)
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert data["identity"] == identity and len(data["history"]) == meta["step"]
    assert fingerprint(data["norm"]) == meta["norm"] == fingerprint(norm)
    m.load_state_dict(data["layer"])
    opt.load_state_dict(data["optimizer"])
    assert states(m, opt, meta["step"]).items() <= meta.items()
    return data["history"], data["curve"]


def fit(folder, identity, mode, bank, order, initial, norm, panels, pilot=None):
    m, opt = fresh(initial, bank.x.device)
    start = fingerprint(m)
    assert start == fingerprint(initial)
    history, curve = [], {}
    if (folder / "latest.json").exists():
        history, curve = reload(folder, identity, m, opt, norm)
        print("Restored", mode, len(history), flush=True)
    else:
        curve["0"] = observe(m, norm, panels, mode)
    per = CFG["steps_per_epoch"]
    assert len(order) == TOTAL and len(history) % per == 0
    for i in range(len(history), TOTAL):
        sample = bank.sample(order[i], mode == "raw_joint")
        history.append(update(m, opt, norm, sample, mode, i))
        if pilot is not None and i < len(pilot):
            np.testing.assert_allclose(
                history[i][:8], pilot[i][:8], rtol=1e-5, atol=1e-6
            )
        if (i + 1) % 25 == 0 or i == 0:
            print(
                folder.parent.name,
                mode,
                i + 1,
                "/",
                TOTAL,
                "mean loss %.6f" % np.mean([s[1] for s in history[-25:]]),
                flush=True,
            )
        if (i + 1) % per == 0:
            epoch = (i + 1) // per
            if epoch in CFG["curve"]:
                curve[str(epoch)] = observe(m, norm, panels, mode)
            checkpoint(folder, identity, m, opt, norm, history, curve)
    # Always return freshly read checkpoint parameters, including after a restart.
    history, curve = reload(folder, identity, m, opt, norm)
    assert len(history) == TOTAL and [s[0] for s in history] == [
        rate(i) for i in range(TOTAL)
    ]
    assert set(curve) == set(map(str, CFG["curve"]))
    save(
        folder / "training.json",
        dict(
            start=start,
            history=history,
            curve=curve,
            latest=read(folder / "latest.json"),
        ),
    )
    with atomic(folder / "curve.csv") as path:
        with path.open("w", newline="") as f:
            csv_out = csv.writer(f)
            csv_out.writerow(
                ["epoch", "update", "set", "span", "task", "common_loss", "own_loss"]
            )
            for epoch, sets in curve.items():
                for key, (common, own) in sets.items():
                    spans = CFG[
                        "transfer_spans"
                        if key == "later_transfer"
                        else "training_spans"
                    ]
                    for i, n in enumerate(spans):
                        for j, label in enumerate(("bow", "order")):
                            csv_out.writerow(
                                [
                                    epoch,
                                    int(epoch) * per,
                                    key,
                                    n,
                                    label,
                                    common[i][j],
                                    own[i][j],
                                ]
                            )
    with torch.no_grad():
        return (*norm, m.matrices())
