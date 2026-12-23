"""Only artificial tensors. Neither the training pool nor a real checkpoint may be loaded."""

import hashlib
import sys
import math
import numpy as np
import torch
from .identity import ROOT, emit, read, verify
from .net import Model, components, mass, factors
from .metrics import measure

N = 32
T = 4096
SEEDS = (381, 382)
ARMS = ("B", "F", "T", "C")
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def make(count, n, seed):
    # Prices in quoted ticks, ordinary movement and occasional discontinuity.
    g = torch.Generator().manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)

    amp = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float64)[
        torch.arange(count) % 4, None
    ]
    move = (r(count, n) + 0.45 * r(count, n // 8).repeat_interleave(8, 1)) * amp
    jump = (torch.rand(count, n, generator=g) < 0.025) * r(count, n) * amp * 8
    c = move.round().add(jump.round()).cumsum(1)
    o = torch.cat([torch.zeros(count, 1), c[:, :-1]], 1)
    o[:, 1:] += (0.25 * amp * r(count, n - 1)).round()
    u = (0.6 * amp * r(count, n).abs()).round()
    low = (0.6 * amp * r(count, n).abs()).round()
    p = (
        torch.stack([o, torch.maximum(o, c) + u, torch.minimum(o, c) - low, c], -1)
        + 5000
    )
    assert p.min() > 1
    return p


def scale(pool):
    y = pool.log() * 10000
    move = y[:, :, 3].diff(dim=1).abs()
    u = float(torch.quantile(move[move > 0], 0.5))
    return u, max(
        1.0, float(torch.quantile(y[:, :, 1].amax(1) - y[:, :, 2].amin(1), 0.5)) / u
    )


def config(seed):
    torch.manual_seed(seed)
    net = Model(N, 32, 256)
    pool = make(T * 4, N, seed + 100)
    # Balanced volatility classes, same order across arms.
    return net, pool.view(T, 4, N, 4), scale(pool)


def terms(net, p, u, r, w):
    x, q, a = factors(p, u)
    z = net.encoder(x, a)
    out = net.decoder(z.flatten(0, 1), True)
    return components(out, z, q, a, 0, N, u, w, r)


def vec(g):
    return torch.cat([a.flatten() for a in g])


def setup():
    rev = verify()
    records = []
    for s in SEEDS:
        net, pool, (u, R) = config(s)
        for arm in ARMS:
            w = mass(N, arm in ("F", "C"))
            for i in range(3):
                p, length = terms(net, pool[i], u, R if arm in ("T", "C") else None, w)
                gp = vec(
                    torch.autograd.grad(p, net.encoder.parameters(), retain_graph=True)
                )
                gl = vec(torch.autograd.grad(length, net.encoder.parameters()))
                records.append(
                    [
                        s,
                        arm,
                        i,
                        float(gp.norm()),
                        float(gl.norm()),
                        float(torch.nn.functional.cosine_similarity(gp, gl, dim=0)),
                    ]
                )
    beta = float(
        np.median([a[3] for a in records]) / np.median([a[4] for a in records])
    )
    assert np.isfinite(beta) and beta > 0
    emit("common.json", dict(commit=rev, beta=beta, calibration=records))
    print("common", beta)


@torch.no_grad()
def predict(m, p, u):
    x, _, a = factors(p, u)
    z = m.encoder(x, a, N - 1)[:, 0]
    frozen = torch.from_numpy(z.numpy().copy())
    scores, ok, hard, _ = m.decoder(frozen)
    count = scores.argmax(1) + 1
    log_y = frozen.norm(dim=1).double().log()[:, None, None] + hard.double() * (u / 1e4)
    y = log_y.exp().masked_fill(~ok[..., None], torch.nan).flip(1)
    return y, count


@torch.no_grad()
def assess(m, u, q, probe):
    y, n = predict(m, q, u)
    stats, _, hit = measure(q.numpy(), y.numpy(), n.numpy(), np.ones(len(q)))
    full = n == N
    old = hit[:, : N // 8].mean(1)
    recent = hit[:, -N // 8 :].mean(1)

    def field(v):
        return float(v.mean())

    t = stats["turns"]
    row = dict(
        length=stats["length"],
        joint=stats["joint"],
        old=field(old),
        recent=field(recent),
        recall=t["all"]["recall"],
        one=t["one_tick"]["recall"],
        false=t["all"]["false_or_missing"],
        flat=t["flat"]["false_or_missing"],
        half_tick=stats["half_tick"],
        first=field(hit[:, 0]),
        other_early=field(hit[:, 1 : N // 8]),
        old_count=old.tolist(),
        right=full.tolist(),
    )
    if probe:
        row["wick"] = {}
        for f, sgn, key in [(1, 1, "upper"), (2, -1, "lower")]:
            for j in [0, 1, 2, 15, 31]:
                edit = q.clone()
                edit[:, j, f] += sgn
                w, k = predict(m, edit, u)
                diff = w - y
                gain = diff[:, j, f] * sgn
                diff[:, j, f] = 0.0
                ok = (
                    full
                    & (k == N)
                    & (gain >= 0.5)
                    & (gain <= 1.5)
                    & (diff.abs().amax((1, 2)) < 0.5)
                )
                row["wick"][key + str(j + 1)] = float(ok.double().mean())
    return row


def run(seed, arm):
    rev = verify()
    assert seed in SEEDS and arm in ARMS
    common = read(ROOT / "reports/20261223_cpu/common.json")
    assert common["commit"] == rev
    net, pool, (u, R) = config(seed)

    def checks(vals):
        return hashlib.sha256(
            b"".join(x.detach().numpy().tobytes() for x in vals)
        ).hexdigest()

    start = checks(net.state_dict().values())
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0, foreach=False)
    w = mass(N, arm in ("F", "C"))
    r = R if arm in ("T", "C") else None
    dev = make(256, N, 71123)
    hist = {}
    points = [0, 512, 1024, 2048, 3072, T]
    hashes = []
    for k in range(T + 1):
        if k:
            opt.zero_grad(set_to_none=True)
            p, length = terms(net, pool[k - 1], u, r, w)
            f = p + common["beta"] * length
            f.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.param_groups[0]["lr"] = 0.00005 + 0.00195 * 0.5 * (
                1 + math.cos(math.pi * k / T)
            )
            opt.step()
        if k in points:
            hist[str(k)] = assess(net, u, dev, k == T)
            h = hist[str(k)]
            print(
                seed,
                arm,
                k,
                *[
                    round(h[a], 4)
                    for a in ("length", "joint", "old", "recall", "false")
                ],
                flush=True,
            )
            hashes.append(checks(net.state_dict().values()))
    emit(
        f"{seed}-{arm}.json",
        dict(
            commit=rev,
            arm=arm,
            seed=seed,
            steps=T,
            panel=checks([dev]),
            train=checks([pool]),
            initial=start,
            model_hashes=hashes,
            unit=u,
            R=R,
            beta=common["beta"],
            curve=hist,
        ),
    )


def decision():
    rev = verify()
    res = {}
    for s in SEEDS:
        data = [read(ROOT / f"reports/20261223_cpu/{s}-{a}.json") for a in ARMS]
        assert all(
            d["commit"] == rev and d["seed"] == s and d["arm"] == a and d["steps"] == T
            for a, d in zip(ARMS, data)
        )
        for k in ("initial", "train", "unit", "R", "beta", "panel"):
            assert len({d[k] for d in data}) == 1
        b, f, t, c = [d["curve"][str(T)] for d in data]
        joint = np.logical_and(b["right"], c["right"])
        gain = np.array(c["old_count"]) - np.array(b["old_count"])
        common = float(gain[joint].mean()) if joint.any() else None
        changes = {
            k: (c[k] - b[k]) * (-1 if k in ("false", "flat") else 1)
            for k in [
                "length",
                "joint",
                "recent",
                "recall",
                "one",
                "false",
                "flat",
                "half_tick",
                "other_early",
            ]
        }
        wick = {k: c["wick"][k] - b["wick"][k] for k in b["wick"]}
        tip = bool(
            common is not None
            and common > 0
            and gain.mean() > 0.02
            and min(changes.values()) >= -0.02
            and min(wick.values()) >= -0.02
        )
        res[str(s)] = {
            "gain": float(gain.mean()),
            "common_n": int(joint.sum()),
            "common_gain": common,
            "signed_changes": changes,
            "wick_changes": wick,
            "candidate_pass": tip,
        }
        print(s, res[str(s)])
    emit(
        "decision.json",
        dict(
            results=res,
            eligible_for_further_design=all(v["candidate_pass"] for v in res.values()),
            gpu=False,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "common":
        setup()
    elif sys.argv[1] == "decision":
        decision()
    else:
        run(int(sys.argv[1]), sys.argv[2])
