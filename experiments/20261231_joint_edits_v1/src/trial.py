"""Model inputs come solely from synthetic price paths."""

import sys
import hashlib
import math
from pathlib import Path
from statistics import median
import torch
from base import ensure, save, sha, ROOT
from model import Model, relative, N
from edits import (
    pairs,
    sources,
    order,
    level,
    episodes,
    objective,
    measures,
    axis_report,
    retrieval,
    orbit,
)

ARMS = ("price", "within", "shuffle", "shared", "signed")


def digest(net):
    return hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()


def live(net, q):
    x, valid, _, _ = relative(q, torch.full((len(q),), N))
    m = net.joint.matrices()
    c = net.joint.pack(net.hidden(x, valid), m)
    return c, net.decode(c, m, valid), x


def losses(net, step, kind):
    base = sources(3, step)
    c, y, x = live(net, orbit(base))
    e = y - x
    p = (e.abs().sum() + (e[:, :, 1:] - e[:, :, :1]).abs().sum()) / (
        len(e) * (7 * N - 1)
    )
    z, _ = measures(c)
    phase = pairs(order(base)) if kind == "signed" else None
    return p, objective(z, kind, phase, step)


def calibration(net):
    ps = [
        p
        for n, p in net.named_parameters()
        if n.startswith(("encoder.", "joint.", "start.", "end"))
        and not n.endswith("router")
    ]
    ratios = []
    for i in range(8):
        p, r = losses(net, 5000 + i, "shared")

        def norm(loss):
            return (
                torch.cat(
                    [
                        g.flatten()
                        for g in torch.autograd.grad(loss, ps, retain_graph=True)
                    ]
                )
                .norm()
                .item()
            )

        ratios.append(norm(p) / norm(r))
    return dict(weight=min(0.1, 0.5 * median(ratios)), ratios=ratios)


def turns(y):
    d = y[:, :, 3].diff(dim=1).sign()
    return d[:, :-1] * (d[:, :-1] * d[:, 1:] < 0)


def accuracy(y, x):
    e = (y - x).abs()
    a, b = turns(y), turns(x)
    return dict(
        mean=e.mean().item(),
        old=e[:, :8].mean().item(),
        recent=e[:, -8:].mean().item(),
        high=e[:, :, 1].mean().item(),
        low=e[:, :, 2].mean().item(),
        p99=e.quantile(0.99).item(),
        recall=(b[a == b] != 0).sum().item() / (b != 0).sum().item(),
        false=((a != 0) & (a != b)).sum().item() / a.numel(),
    )


def evaluate_retrieval(v):
    d = retrieval(v)
    d["episode"] = d["episode"].tolist()
    return d


@torch.no_grad()
def assess(net, controls=False):
    base = sources(96, 7000)

    def outputs(q):
        a, b, c = zip(*(live(net, u) for u in q.split(96)))
        return torch.cat(a), torch.cat(b), torch.cat(c)

    c, y, x = outputs(orbit(base))
    result = dict(price=accuracy(y, x), axis=axis_report(c, pairs(order(base))))
    for name, rule, seed in (("order", order, 8000), ("level", level, 9000)):
        q = episodes(512, seed, rule)
        c, y, x = outputs(q)
        result[name] = dict(content=evaluate_retrieval(c), prices=accuracy(y, x))
        if controls:
            result[name].update(
                raw=evaluate_retrieval(x.flatten(1)),
                mid_products=evaluate_retrieval(pairs(level(q.reshape(-1, 4, 8, 4)))),
                oracle=evaluate_retrieval(pairs(rule(q.reshape(-1, 4, 8, 4)))),
            )
    return result


def fit(net, kind, steps, first, lr, weight):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, foreach=False)
    trace = {}
    sums = torch.zeros(2)
    for i in range(1, steps + 1):
        opt.param_groups[0]["lr"] = lr * (0.55 + 0.45 * math.cos(math.pi * i / steps))
        opt.zero_grad(set_to_none=True)
        p, r = losses(net, first + i, kind)
        (p + (weight if kind != "price" else 0.0) * r).backward()
        for group in net.groups():
            torch.nn.utils.clip_grad_norm_(group, 1.0, error_if_nonfinite=True)
        opt.step()
        sums += torch.stack((p, r)).detach()
        if i % 128 == 0:
            print(kind, i, (sums / 128).tolist(), flush=True)
            trace[i] = dict(losses=(sums / 128).tolist())
            sums.zero_()
            if first == 2000 and i in (128, 640):
                trace[i].update(test=assess(net))
    return trace


def main(seed, kind, dest):
    ensure(seed in (873, 874) and kind in ARMS and not dest.exists(), "locked arm")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    net = Model()
    data = dict(
        seed=seed, arm=kind, initial_sha=digest(net), release=sha(ROOT / "release.json")
    )
    if kind == "price":
        data["initial"] = assess(net, True)
    data["common"] = fit(net, "price", 768, 0, 0.001, 0.0)
    data.update(parent=digest(net), calibration=calibration(net))
    if kind == "price":
        data["warm"] = assess(net)
    data["curve"] = fit(net, kind, 640, 2000, 0.0003, data["calibration"]["weight"])
    data["end"] = digest(net)
    save(dest, data)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
