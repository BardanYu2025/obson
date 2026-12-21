"""Bounded synthetic experiment. No external inputs or neural runs on market data."""

import copy, sys
import numpy as np
import torch
from .identity import CFG, ROOT, release, revision, save, sha
from .artificial import candles, encode, twins, snippets
from .focus import Joint, lookup
from .attention import timeline
from .train import loss
from .data import clear
from .measure import fit, apply
from .transport import encode as compress, decode


def batch(x, step, g):
    k = len(x) // 2
    length = torch.randint(2, 513, (k, 1), generator=g).repeat_interleave(2, 0)
    width = 4 * 2 ** (step % 4)
    cut = torch.randint(1, 512 // width - 1, (k, 1), generator=g).repeat_interleave(
        2, 0
    )
    t = torch.arange(512)[None]
    keep = t >= 512 - length
    return x, clear(x, keep), keep, (t // width != cut)


def run(seed):
    g = torch.Generator().manual_seed(seed + 700)
    torch.manual_seed(seed)
    net = Joint()
    initial = copy.deepcopy(net.focus)
    opts = [
        torch.optim.AdamW(m.parameters(), lr=CFG["lr"], foreach=False)
        for m in (net.base, net.focus)
    ]
    curve = []
    for i in range(CFG["steps"]):
        x = encode(candles(CFG["batch"], g))
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        inp = batch(x, i, g)
        losses = loss(net.base, inp)
        a, b = net.focus.objective(
            x, CFG["train_lengths"][i % len(CFG["train_lengths"])]
        )
        joint = losses @ torch.tensor(CFG["weights"]) + a + b
        assert torch.isfinite(joint)
        joint.backward()
        for part in net.base.parts() + [list(net.focus.parameters())]:
            torch.nn.utils.clip_grad_norm_(part, 1, error_if_nonfinite=True)
        for opt in opts:
            opt.step()
        if not i or (i + 1) % 128 == 0:
            curve.append(
                dict(
                    step=i + 1,
                    terms=losses.detach().tolist() + [a.item(), b.item()],
                    mix=net.focus.mix().detach().tolist(),
                )
            )
    return net, initial, curve


def score(features, y, ncal, k):
    train = features[:ncal].astype("f8")
    val = features[ncal:].astype("f8")
    answer = y[ncal:]
    r = fit(train, y[:ncal], k)
    pred = apply(val, r).argmax(1)
    acc = pred == answer
    return dict(
        both=float((acc[::2] & acc[1::2]).mean()),
        change=float((pred[::2] != pred[1::2]).mean()),
        acc=float(acc.mean()),
        equal=float((val[::2] == val[1::2]).all(1).mean()),
    )


def paired_views(net, init, raw, position, span, lower):
    evidence = {}
    loc = []
    verified = 0
    oracle_w = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    for i in range(0, len(raw), 128):
        x = encode(raw[i : i + 128])
        p = timeline(x).float()
        word = net.stored(x)
        truth, base, h = net.readback(word)
        assert torch.equal(truth, x) and torch.equal(
            base, net.base.read(net.base(x, True))
        )
        z = net.focus.slots(p)
        assert torch.equal(h, (z[0] - 512).float() / 511)
        if i == 0:
            for a in word[:4].long().numpy():
                assert np.array_equal(a, decode(compress(a)))
                verified += 1
        _, idx = lookup(p, net.focus.mix(), span)
        loc.append(idx[::2, int(lower)])
        provided = {length: lookup(p, oracle_w, length)[1] for length in [32, 511]}
        source = dict(
            base=base,
            active=torch.cat([base, h], 1),
            local=h,
            blind=net.focus.slots(p, init.mix())[0],
            oracle_index=net.focus.slots(p, override=provided)[0],
            shifted=net.focus.slots(p, mode="shift")[0],
            static=net.focus.slots(p, oracle_w, mode="none")[0],
            bins=net.focus.slots(p, oracle_w, mode="bin")[0],
            dct=net.focus.slots(p, oracle_w, mode="dct")[0],
            random_encoder=init.slots(p, oracle_w)[0],
        )
        for key, v in source.items():
            if key not in ("base", "active", "local"):
                v = torch.cat([base, (v - 512).float() / 511], 1)
            evidence.setdefault(key, []).append(v.numpy())
    return (
        {k: np.concatenate(v) for k, v in evidence.items()},
        float(
            (torch.cat(loc)[CFG["nfit"] :] == position[CFG["nfit"] :]).float().mean()
        ),
        verified,
    )


def measures(net, initial):
    g = torch.Generator().manual_seed(90678)
    n = CFG["nfit"] + CFG["ntest"]
    ncal = 2 * CFG["nfit"]
    results = {}
    for lower in (False, True):
        for span in (32, 511):
            state = g.get_state()
            p, y, ind = twins(n, g, span, lower)
            g.set_state(state)
            std, z, idx = twins(n, g, span, lower, True)
            assert torch.equal(ind, idx)
            assert torch.equal(p[::2] - p[1::2], std[::2] - std[1::2])
            pairs, loc, k = paired_views(net, initial, p, ind, span, lower)
            ctrl, _, _ = paired_views(net, initial, std, idx, span, lower)
            # Fit on the same mix of both interventions, then separate them.
            r = {}
            for label, xx in pairs.items():
                zz = ctrl[label]
                train = np.vstack((xx[:ncal], zz[:ncal]))
                yt = np.r_[y[:ncal], z[:ncal]]

                def judge(a, b, quad):
                    u = np.vstack((train, a[ncal:]))
                    return score(
                        np.hstack((u, u * u)) if quad else u,
                        np.r_[yt, b[ncal:]],
                        2 * ncal,
                        3,
                    )

                r[label] = dict(
                    flip=judge(xx, y, False),
                    control=judge(zz, z, False),
                    quadratic=judge(xx, y, True),
                    ctrl_quadratic=judge(zz, z, True),
                )
            results[f"wick-{span}-{int(lower)}"] = dict(
                location=loc, readers=r, serialized=k
            )
        p, y, addr = snippets(n, g, lower)
        views, loc, k = paired_views(net, initial, p, addr, 511, lower)
        results[f"order-{int(lower)}"] = dict(
            location=loc,
            serialized=k,
            readers={key: score(x, y, ncal, 2) for key, x in views.items()},
        )
    return results


def one(seed, dest):
    net, initial, curve = run(seed)
    net.eval()
    with torch.no_grad():
        results = measures(net, initial)
        sample = encode(candles(16, torch.Generator().manual_seed(774)))
        path = dest / f"artificial-{seed}.pt"
        torch.save(net.state_dict(), path)
        check = Joint()
        check.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        assert torch.equal(check.stored(sample), net.stored(sample))
    return dict(curve=curve, results=results, state_sha=sha(path))


def main():
    assert __debug__
    seal = release()
    rev = revision()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = ROOT / "runs/screen"
    out.mkdir(parents=True, exist_ok=True)
    seed = int(sys.argv[1])
    assert seed in CFG["seeds"]
    path = out / f"{seed}.json"
    assert not path.exists()
    save(path, dict(release=seal, commit=rev, seed=seed, **one(seed, out)))
    print("Synthetic only", seed, sha(path), flush=True)


if __name__ == "__main__":
    main()
