"""Synthetic CPU only. Identical paths except the route from the zoom score to the stored chart."""

import sys, math, hashlib, time
from pathlib import Path
from statistics import median
import torch
from torch import nn
from base import ROOT, sha, read, ensure, save
from network import Screen, D
from objective import price
from sim import sample, tensor, make
from zoom import layout, outcomes, rules, summarize, aggregate, OLD


def verify():
    for name, h in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / name) == h, name)
    return sha(ROOT / "release.json")


def restore(folder, seed):
    meta = read(ROOT / "configs/parents.json")[str(seed)]
    path = folder / f"{seed}-warm.pt"
    ensure(sha(path) == meta["checkpoint"], "synthetic parent")
    weights, _ = torch.load(path, weights_only=True, map_location="cpu")
    for name in ("beta", "adjust"):
        ensure(torch.count_nonzero(weights.pop(name)) == 0, "unused control")
    net = Screen()
    net.load_state_dict(weights, strict=True)
    for layer in net.encoder:
        layer.router.requires_grad_(False)
    return net


def fingerprint(net, head):
    return hashlib.sha256(
        b"".join(
            t.detach().numpy().tobytes() for m in (net, head) for t in m.parameters()
        )
    ).hexdigest()


class Reader(nn.Module):
    # Additive attention with a freely learned relative direction.
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(D, D, bias=False)
        self.query = nn.Linear(D, D, bias=False)
        self.read = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, 1))

    def forward(self, h):
        t = self.key(h[:, :OLD])[:, None] + self.query(h[:, OLD:])[:, :, None]
        return self.read(t).squeeze(-1)


def direct(x):
    # Explicit local four-price reference of equal width. Does not use future bars.
    return x.repeat(1, 1, D // 4)


def loss(a, g):
    # Regression, including zeros. Scaling of target is numerical only.
    return (a - 4 * g).square().mean()


def compute(net, head, x, g, arm):
    m = net.joint.matrices()
    z = net.write(x, m)[0]
    y = net.readback(z, m)
    h = net.joint.unpack(z, m)
    if arm == "P":
        h = h.detach()
    v = head(h)
    return price(y, x), loss(v, g), y, v


def grads(net, head, x, g):
    a, b, _, _ = compute(net, head, x, g, "J")
    p = [t for t in net.groups()[0] if t.requires_grad]

    def v(k):
        return torch.cat(
            [t.flatten() for t in torch.autograd.grad(k, p, retain_graph=True)]
        )

    i, j = v(a), v(b)
    ensure(min(i.norm(), j.norm()) > 0 and torch.isfinite(i + j).all(), "gradients")
    return [
        float(i.norm()),
        float(j.norm()),
        float(torch.nn.functional.cosine_similarity(i, j, dim=0)),
    ]


def prices(x, y):
    e = (x - y).abs()

    def turn(y):
        d = y[:, 1:, 3] - y[:, :-1, 3]
        return (d[:, 1:] * d[:, :-1] < 0) * d[:, :-1].sign()

    def wick(y):
        o, h, l, c = y.unbind(-1)
        return torch.stack([h - torch.maximum(o, c), torch.minimum(o, c) - l], -1)

    t = turn(x)
    u = turn(y)
    return dict(
        mae=float(e.mean()),
        old=float(e[:, :8].mean()),
        recent=float(e[:, -8:].mean()),
        wick=float((wick(x) - wick(y)).abs().mean()),
        p99=float(e.quantile(0.99)),
        recall=float((u[t != 0] == t[t != 0]).float().mean()),
        false=float((u[t == 0] != 0).float().mean()),
    )


@torch.no_grad()
def evaluate(net, head, bench, n, w, start, detail):
    # No fine view enters network, price normalization, attention, or raw benchmark.
    tape = make(n, w, start)
    p = layout(tape)
    x = tensor(p)
    mats = net.joint.matrices()

    def read_only(rows):
        z = net.write(rows, mats)[0]
        return head(net.joint.unpack(z, mats)), net.readback(z, mats)

    score, decoded = map(torch.cat, zip(*(read_only(v) for v in x.split(96))))
    simple = bench(direct(x))
    g, b = outcomes(tape)
    scores = dict(net=score.numpy(), raw=simple.numpy())
    if detail:
        # Adversarial order-only diagnostic: same price coordinates and query, not a natural tape.
        perm = torch.randperm(OLD, generator=torch.Generator().manual_seed(231761))
        xp = torch.cat((x[:, :OLD][:, perm], x[:, OLD:]), 1)
        scores["permuted"] = torch.cat([read_only(v)[0] for v in xp.split(96)])[
            ..., perm.argsort()
        ].numpy()
        scores.update(rules(p))
    v = summarize(g, b, scores)
    out = dict(price=prices(x, decoded), test=aggregate(v))
    if detail:
        out["by_family"] = [
            aggregate({k: a[j::4] for k, a in v.items()}) for j in range(4)
        ]
        out["per_chart"] = {k: a[:, :2].tolist() for k, a in v.items()}
    return out


def run(folder, seed, arm, target):
    ensure(arm in ("J", "P") and seed in (873, 874) and not target.exists(), "id")
    release = verify()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    net = restore(folder, seed)
    head = Reader()
    bench = Reader()
    bench.load_state_dict(head.state_dict())
    init = fingerprint(net, head)
    cal = [grads(net, head, *sample(32, 16, 731000 + i)) for i in range(8)]
    weight = median(a / b for a, b, _ in cal) * 0.25
    groups = [[p for p in q if p.requires_grad] for q in net.groups()] + [
        list(head.parameters()),
        list(bench.parameters()),
    ]
    opt = torch.optim.AdamW(
        [dict(params=q) for q in groups], weight_decay=0.01, foreach=False
    )
    out = dict(
        seed=seed,
        arm=arm,
        init=init,
        release=release,
        parent=sha(folder / f"{seed}-warm.pt"),
        parameters=[sum(v.numel() for v in q) for q in groups],
        weight=weight,
        cal=cal,
        curve={},
    )
    data = hashlib.sha256()
    t = time.perf_counter()
    steps = 2048
    for i in range(steps + 1):
        if i:
            x, g = sample(32, 16, 732000 + i)
            for v in (x, g):
                data.update(v.numpy().tobytes())
            opt.zero_grad(set_to_none=True)
            a, b, _, _ = compute(net, head, x, g, arm)
            c = loss(bench(direct(x)), g)
            total = a + weight * (b + c)
            ensure(torch.isfinite(total), "bad update")
            total.backward()
            for k, (params, group) in enumerate(
                zip(groups, opt.param_groups, strict=True)
            ):
                group["lr"] = (0.00015 if k < 2 else 0.002) * (
                    0.55 + 0.45 * math.cos(i * math.pi / steps)
                )
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
        if i in (0, 128, 512, 1024, 1536, 2048):
            a = evaluate(net, head, bench, 256, 16, 738010, False)
            a["grad_if_joint"] = grads(net, head, *sample(32, 16, 738011))
            out["curve"][i] = a
            print(i, a["price"]["mae"], a["test"]["scores"]["net"]["gain"], flush=True)
    out.update(
        data=data.hexdigest(),
        end=fingerprint(net, head),
        seconds=time.perf_counter() - t,
        results={
            w: evaluate(net, head, bench, 2048, w, 739000 + w, True) for w in (16, 8)
        },
    )
    save(target, out)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
