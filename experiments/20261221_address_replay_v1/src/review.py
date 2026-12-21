"""One attribution check. Only the two checked synthetic models can be loaded."""

from pathlib import Path
import os
import torch
import numpy as np
from .identity import CFG, ROOT, read, save, sha, release, revision
from .focus import Joint, projection, surrounding
from .attention import timeline, Memory
from .artificial import encode, twins, snippets
from .measure import fit, apply

N = 2 * CFG["nfit"]
R = CFG["nfit"] + CFG["ntest"]


def write(net, x):
    # Store four nine-bit pointers only, no neighborhood or target in this plane.
    base = net.base(x, True)
    _, loc = net.focus.slots(timeline(x).float())
    ptr = torch.cat(loc, 1)
    bit = 2 ** torch.arange(9)
    z = base.clone()
    z[:, 300:336, 1] = 2 * x[:, 300:336, 1] + ((ptr[..., None] & bit) > 0).flatten(1)
    return z


def view(net, record):
    bits = record[:, 300:336, 1].long().remainder(2).reshape(-1, 4, 9)
    addresses = (bits * 2 ** torch.arange(9)).sum(2)
    z = record.clone()
    z[:, 300:336, 1] = torch.floor(z[:, 300:336, 1] / 2)
    return net.base.recover(z, True), net.base.read(z), addresses


def endpoint(p, a):
    # Read only the four prices at the four pointers and terminal prices.
    taps = []
    row = torch.arange(len(p))
    for k in range(4):
        side = k % 2
        price = p[row, a[:, k], side + 1]
        taps.append(
            projection((price[:, None] - p[:, -1, [side + 1, 3]]) * (1 - 2 * side))
        )
        taps.append((a[:, k : k + 1].float() - 255) / 255)
    return torch.cat(taps, 1)


def classify(train, y, test, k):
    return apply(test, fit(train, y, k)).argmax(1)


def report(guess, y):
    hit = guess == y
    return dict(
        both=float(hit.reshape(-1, 2).all(1).mean()),
        one=float(hit.mean()),
        change=float((guess[::2] != guess[1::2]).mean()),
    )


def replay(net, raw, scope, init=None):
    # Store first, then query. Only the oracle has access to true extreme indices.
    cols = {}

    def put(key, x):
        cols.setdefault(key, []).append(x.numpy())

    for part in raw.split(96):
        x = encode(part)
        z = write(net, x)
        restored, g, idx = view(net, z)
        assert torch.equal(x, restored)
        assert torch.equal(net.base.read(net.base(x, True)), g)
        p = timeline(restored).float()
        perfect = torch.stack(
            [
                op(p[:, 511 - n : 511, k], 1) + 511 - n
                for n in (32, 511)
                for k, op in [(1, torch.argmax), (2, torch.argmin)]
            ],
            1,
        )
        half = torch.tensor([16, 16, 255, 255])
        start = torch.tensor([479, 479, 0, 0])
        shift = start + (idx - start + half) % (511 - start)
        if scope == "wick":
            for k, a in [("pointer", idx), ("correct", perfect), ("wrong", shift)]:
                put(k, torch.cat([g, endpoint(p, a)], 1))
        else:
            put("G", g)
            put("untrained", init.read(init(restored, True)))
            put("fixed", p[:, :, [1, 3]].reshape(-1, 16, 32, 2).mean(2).flatten(1))
            q = scope
            for tag, a in [("L", idx), ("correct", perfect), ("wrong", shift)]:
                center = a[:, 2 + q : 3 + q]
                y, ok = surrounding(p, center)
                put(tag, torch.cat([y[:, 0], ok[:, 0].float()], 1))
            put(
                "compressed",
                net.focus.slots(p)[0][:, 12 + 4 * q : 16 + 4 * q].float() / 511,
            )
            put("address", idx.float())
            put("sign", torch.sign(p[:, -1, 3] - p[:, 0, 0]))
    return {k: np.concatenate(v).astype("f8") for k, v in cols.items()}


def wick(net, x, y, x2, y2):
    a = replay(net, x, "wick")
    b = replay(net, x2, "wick")
    out = {}
    for tag in a:
        u, v = a[tag], b[tag]
        coef = fit(np.vstack((u[:N], v[:N])), np.r_[y[:N], y2[:N]], 3)
        out[tag] = dict(
            flip=report(apply(u[N:], coef).argmax(1), y[N:]),
            stable=report(apply(v[N:], coef).argmax(1), y2[N:]),
        )
    return out


def study(net, init, x, y, side):
    f = replay(net, x, side, init)
    assert (f["sign"][::2] == f["sign"][1::2]).all()
    out = {}
    for key in ["L", "correct", "wrong", "address", "compressed", "G"]:
        pred = classify(f[key][:N], y[:N], f[key][N:], 2)
        out[key] = report(pred, y[N:])
    # Unknown to the synthetic encoders: does the local change agree with the
    # whole-window direction? No direction or local labels for the joint fit.
    ok = f["sign"] != 0
    target = ((y if not side else (1 - y)) == (f["sign"] > 0)).astype(int)
    train = ok & (np.arange(len(x)) < N)
    test = ok & ~train
    out["eligible_pairs"] = int(test.sum() // 2)

    def scaled(v):
        return (v - v[train].mean(0)) / v[train].std(0).clip(0.001)

    for k, z in [
        ("G", "L"),
        ("G", "compressed"),
        ("untrained", "L"),
        ("G", "wrong"),
        ("fixed", "L"),
        ("G", "correct"),
    ]:
        a = scaled(f[k])
        b = scaled(f[z])
        for kind, u in [
            ("add", np.c_[a, b]),
            ("product", (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)),
        ]:
            pred = classify(u[train], target[train], u[test], 2)
            out[f"{k}_{z}_{kind}"] = report(pred, target[test])
    # Exact context and local signs are an arithmetic ceiling, never in model inputs.
    u = f["correct"][:, 8:12]
    assert (
        (u[:, :2].sum(1) < u[:, 2:].sum(1)) == ((y == 1) if not side else (y == 0))
    ).all()
    return out


@torch.no_grad()
def examine(s, source):
    torch.manual_seed(s)
    init = Memory().eval()
    net = Joint().eval()
    net.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    g = torch.Generator().manual_seed(90678)
    results = {}
    for lower in (False, True):
        for span in (32, 511):
            state = g.get_state()
            x, y, at = twins(R, g, span, lower)
            g.set_state(state)
            x2, y2, at2 = twins(R, g, span, lower, True)
            assert torch.equal(at, at2) and torch.equal(
                x[::2] - x[1::2], x2[::2] - x2[1::2]
            )
            results[f"wick-{span}-{int(lower)}"] = wick(net, x, y, x2, y2)
        x, y, at = snippets(R, g, lower)
        results[f"order-{int(lower)}"] = study(net, init, x, y, int(lower))
    return results


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path(os.environ["ARTIFICIAL"])
    seal, commit = release(), revision()
    out = ROOT / "runs/probe"
    out.mkdir(exist_ok=True, parents=True)
    for seed, rec in read(ROOT / "configs/origin.json")["artificial"].items():
        path = out / (seed + ".json")
        src = root / rec["file"]
        assert (
            not path.exists()
            and sha(src) == rec["sha256"]
            and sha(root / path.name) == rec["source"]
        )
        r = examine(int(seed), src)
        save(path, dict(seed=seed, source=rec, release=seal, commit=commit, results=r))
        print(seed, sha(path), flush=True)


if __name__ == "__main__":
    main()
