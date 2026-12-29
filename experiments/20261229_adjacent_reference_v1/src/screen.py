"""Small synthetic evidence. Only seed and price reference arguments are accepted."""

from checks import ROOT, seal, ensure, sha
from trial import (
    build,
    walk,
    inputs,
    step,
    optim,
    digest,
    serialize,
    SEEDS,
    STEPS,
    BATCH,
    N,
    target,
    label,
)
from measure import train, targets, standard, remote, Axis
from score import score_price
from model import CONTENT
from probe import fit, parts, compose, boards, bottleneck
import torch
import json, hashlib, sys, time
import numpy as np


def stress(seed):
    q = walk(4096, seed + 218193)
    gen = torch.Generator().manual_seed(900000 + seed)
    # Price shocks; all O/H/L/C of a bar are moved together, not inverted.
    jumps = torch.randint(-6, 7, (len(q), N), generator=gen) * (
        torch.rand((len(q), N), generator=gen) < 0.40
    )
    jumps[:, 0] = 0
    return q + jumps.cumsum(1)[..., None]


def prepare(seed, mode, folder):
    expected = json.loads((ROOT / "configs/parent.json").read_text())[str(seed)]
    net, head = build(seed)
    ensure([digest(net), digest(head)] == expected["initial"], "shared init")
    net.set_reference(mode)
    p = optim(net, head)
    receipt = dict(
        shared_init=expected["initial"],
        parameters=sum(t.numel() for t in net.parameters()),
        init=digest(net),
        price_steps=STEPS,
        curve=[],
    )
    h = hashlib.sha256()
    cal = target(inputs(walk(4096, seed + 10000))[0])
    mu = cal.mean(0, keepdim=True)
    unit = (cal - mu).square().mean((0, 3, 4), keepdim=True).sqrt()
    for i in range(1, STEPS + 1):
        raw = walk(BATCH, seed * 100000 + i)
        h.update(raw.numpy().tobytes())
        x = inputs(raw)[0]
        v = step(net, head, p, x, (target(x) - mu) / unit, i, False)
        if i % 512 == 0 or i == 1:
            receipt["curve"].append(
                [i, float(v[0]), float(net.gap_axis.detach().norm())]
            )
            print(mode, seed, receipt["curve"][-1], flush=True)
    receipt["rows"] = h.hexdigest()
    ensure(receipt["rows"] == expected["addresses"], "synthetic addresses")
    ck = folder / "parent.pt"
    torch.save(net.state_dict(), ck)
    copy = build(seed)[0]
    copy.set_reference(mode)
    copy.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    ensure(digest(copy) == digest(net), "restore")
    return copy.eval().requires_grad_(False), receipt


@torch.no_grad()
def save_record(net, m, q):
    return serialize(
        torch.cat(
            [
                net.record(
                    100 * torch.exp(a.double() / 1e4), torch.full((len(a),), N), m
                )
                for a in q.split(128)
            ]
        )
    )


@torch.no_grad()
def read_price(net, m, z):
    return torch.cat(
        [(1e4 * torch.log(net.recover(a, m) / 100)).float() for a in z.split(128)]
    )


def scale_group(a):
    a = a - a.mean(0)
    return a / a.square().mean().sqrt() / a.shape[1] ** 0.5


def pooled(x, mode):
    blocks = []
    for k in [1, 2, 4, 8]:
        t = x.unfold(1, k, 1)
        q = torch.stack(
            (t[:, :, 0, 0], t[:, :, 1].amax(-1), t[:, :, 2].amin(-1), t[:, :, 3, -1]), 2
        )
        prev = torch.cat([x[:, :1, :1], x[:, :-k, 3:4]], 1)
        if mode == "innovation":
            q = q - prev
        elif mode != "position":
            raise ValueError(mode)
        blocks.append(scale_group(q.flatten(1)))
    return torch.cat(blocks, 1) / 2


def evaluate(z, q, x, seed):
    f = z["fit"]
    t = torch.cat([z["test"], z["shock"]])
    labels = label(q["fit"])
    raw = fit(f, labels.flatten(1), t).reshape(-1, 4, 4)
    point = compose(fit(f, parts(x["fit"]), t))
    prob = bottleneck(f, labels, t, seed)
    ref = remote(x["fit"])
    prediction = fit(f, ref, t)

    # Current return, and level of the same close. They are not used by the probes above.
    def adjacent(a):
        c = a[:, :, 3]
        return torch.cat((c, c[:, 1:] - c[:, :-1]), 1)

    cur = adjacent(x["fit"])
    close = fit(f, cur, t)
    results = {}
    examples = {}
    for k, name in enumerate(("test", "shock")):
        s = slice(k * 4096, (k + 1) * 4096)
        truth = label(q[name])
        score = boards(truth)
        rows = {}
        for method, signal in dict(linear=raw, composed=point, **prob).items():
            rows[method], v = score(signal[s])
            examples[name + "_" + method] = v.numpy()

        def ratio(y, fit_y, p, sep):
            return [
                float(((a - b).square().sum() / (a - c).square().sum()))
                for a, b, c in zip(
                    y.double().split(sep, 1),
                    p.split(sep, 1),
                    fit_y.double().mean(0, keepdim=True).split(sep, 1),
                    strict=True,
                )
            ]

        rows["background"] = ratio(remote(x[name]), ref, prediction[s], 32)
        rows["level_return"] = ratio(adjacent(x[name]), cur, close[s], N)
        results[name] = rows
    return results, examples


def main(seed, mode):
    ident = seal()
    ensure(seed in SEEDS and mode in ("level", "local", "dual", "raw"), "scope")
    torch.set_num_threads(1)
    folder = ROOT / "runs" / f"{mode}-{seed}"
    folder.mkdir(exist_ok=False, parents=True)
    q = dict(
        fit=walk(4096, seed + 30000),
        test=walk(4096, seed + 40000),
        shock=stress(seed),
        write=walk(16384, seed + 50000),
    )
    x = {k: inputs(v)[0] for k, v in q.items()}
    report = dict(release=ident, seed=seed, mode=mode, arms={})
    if mode == "raw":
        c = {
            k: torch.nn.functional.pad(a.flatten(1), (0, CONTENT - 4 * N))
            for k, a in x.items()
        }
    else:
        net, report["price_training"] = prepare(seed, mode, folder)
        m = net.joint.matrices()
        old = {k: save_record(net, m, v) for k, v in q.items()}
        c = {k: v[:, 3:] for k, v in old.items()}
        price = {k: read_price(net, m, old[k]) for k in ("test", "shock")}
        report["price"] = {k: score_price(v, q[k]) for k, v in price.items()}
        if mode == "level":
            expected = json.loads((ROOT / "configs/parent.json").read_text())[str(seed)]
            for k, a in report["price"]["test"].items():
                ensure(
                    np.allclose(a, expected["price"][k], atol=1e-6, rtol=0),
                    "price bridge " + k,
                )
    avg = c["write"].mean(0)
    rms = (c["write"] - avg).square().mean().sqrt()
    base = standard(torch.cat([targets(v) for v in x["write"].split(256)]))
    z = {k: (v - avg) / rms for k, v in c.items()}
    arrays = {}
    arms = ["native", "ordered", "position", "innovation"]
    if mode == "level":
        arms += ["fixed", "shuffled"]
    for arm in arms:
        print(seed, mode, arm, flush=True)
        row = {}
        if arm == "native":
            data = c
        else:
            y = base
            if arm in ("innovation", "position"):
                y = torch.cat([base, pooled(x["write"], arm)], 1) / 2**0.5
            block, row["train"] = train(
                z["write"], y, seed, arm if arm in ("shuffled", "fixed") else "trained"
            )
            path = folder / (arm + ".pt")
            torch.save(dict(weights=block.state_dict(), avg=avg, rms=rms), path)
            saved = torch.load(path, weights_only=True, map_location="cpu")
            block = Axis()
            block.load_state_dict(saved["weights"])
            with torch.no_grad():
                mats = block.matrices()
                data = {
                    k: serialize(Axis.write(v, mats))
                    for k, v in z.items()
                    if k != "write"
                }
                if mode != "raw":
                    for k in ("test", "shock"):
                        back = Axis.restore(data[k], mats) * saved["rms"] + saved["avg"]
                        restored = read_price(
                            net, m, torch.cat((old[k][:, :3], back), 1)
                        )
                        row[k + "_price"] = dict(
                            scores=score_price(restored, q[k]),
                            max_price_drift=float((restored - price[k]).abs().max()),
                            max_inverse=float(
                                (
                                    (back - c[k]).norm(dim=1)
                                    / c[k].norm(dim=1).clamp_min(1e-20)
                                ).max()
                            ),
                        )
        row["read"], new = evaluate(data, q, x, seed)
        arrays.update({arm + "_" + k: v for k, v in new.items()})
        report["arms"][arm] = row
    np.savez_compressed(folder / "boards.npz", **arrays)
    report["files"] = {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
    (folder / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
