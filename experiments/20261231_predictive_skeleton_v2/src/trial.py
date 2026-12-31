"""Exactly one synthetic warm start per seed, no user data or weights."""

import sys, hashlib, math, time
from pathlib import Path
from statistics import median
import torch
from base import ROOT, ensure, sha, save, read
from paths import batch, tape, pair
from skeleton import Study, ARMS, logprices, choose
from objective import price
from evaluate import assess


def fingerprint(net):
    return hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()


def get(j):
    q = tape(16, 700000 + j)
    b, _ = pair(q, 760000 + j)
    x, _, _, s = logprices(torch.cat((q, b)))
    return x, s, choose(q, j)


def audit(net, j):
    x, s, h = get(j)
    loss = price(net.run(x, s)[0], x)
    other = net.masked(*h)
    e = net.groups()[0]

    def gradient(u):
        skip = {id(b.router) for b in net.encoder}
        if net.arm in "PN":
            skip.add(id(net.beta))
        params = [p for p in e if id(p) not in skip]
        g = torch.cat([t.flatten() for t in torch.autograd.grad(u, params)])
        ensure(torch.isfinite(g).all() and g.norm() > 0, "active gradient")
        return g

    a, b = gradient(loss), gradient(other)
    return dict(
        price=float(a.norm()),
        masked=float(b.norm()),
        cos=float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
    )


def advance(net, opt, loss, lr):
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    loss.backward()
    for group in net.groups():
        torch.nn.utils.clip_grad_norm_(group, 1.0, error_if_nonfinite=True)
    opt.step()


def schedule(i, n):
    return 0.55 + 0.45 * math.cos(math.pi * i / n)


def main(seed, arm, dst):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    ensure(
        arm in list(ARMS) + ["warm"] and seed in [873, 874] and not dst.exists(),
        "run identity",
    )
    net = Study()
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.001, weight_decay=0.01, foreach=False
    )
    started = time.perf_counter()
    result = dict(
        seed=seed,
        arm=arm,
        release=sha(ROOT / "release.json"),
        initial=fingerprint(net),
        params=sum(p.numel() for p in net.parameters()),
    )
    data = hashlib.sha256()
    path = dst.parent / f"{seed}-warm.pt"
    if arm == "warm":
        ensure(not path.exists(), "warm exists")
        for i in range(1, 2049):
            x, t = batch(16, i)
            data.update(x.numpy().tobytes())
            data.update(t.numpy().tobytes())
            loss = price(net(x)[0], x)
            advance(net, opt, loss, 0.001 * schedule(i, 2048))
            if i % 256 == 0:
                print(seed, i, float(loss.detach()), flush=True)
        torch.save((net.state_dict(), opt.state_dict()), path)
        prep = net.prepare("M")
        a = [audit(net, 30000 + i) for i in range(8)]
        result.update(
            weight=median(v["price"] / v["masked"] for v in a) / 3,
            calibration=a,
            prep=prep,
            parent_data=data.hexdigest(),
            parent=fingerprint(net),
            checkpoint=sha(path),
        )
    else:
        warm = read(path.with_suffix(".json"))
        ensure(
            warm["seed"] == seed
            and warm["initial"] == result["initial"]
            and warm["release"] == result["release"]
            and sha(path) == warm["checkpoint"],
            "warm match",
        )
        state, optimizer = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(state)
        opt.load_state_dict(optimizer)
        ensure(fingerprint(net) == warm["parent"], "net")
        weight = 0.0 if arm in "PXA" else warm["weight"]
        result.update(
            warm=sha(path.with_suffix(".json")),
            parent=warm["parent"],
            prep=net.prepare(arm),
            weight=weight,
            trace={},
        )
        for j in range(1025):
            if j:
                x, s, h = get(j)
                for val in (x, s, *h):
                    data.update(val.numpy().tobytes())
                loss = price(net.run(x, s)[0], x)
                aux = net.masked(*h)
                advance(net, opt, loss + weight * aux, 0.0002 * schedule(j, 1024))
            if j in [0, 64, 256, 512, 1024]:
                with torch.no_grad():
                    row = assess(net)
                row.update(audit=audit(net, 32000))
                result["trace"][j] = row
                print(seed, arm, j, row["price"]["mae"], flush=True)
        result.update(end=fingerprint(net), data=data.hexdigest())
    result.update(seconds=time.perf_counter() - started)
    save(dst, result)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
