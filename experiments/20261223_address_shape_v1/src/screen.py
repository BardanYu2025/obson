"""Only artificial tensors. Neither the training pool nor a real checkpoint may be loaded."""

import hashlib
import sys
import math
import numpy as np
import torch
from .identity import ROOT, emit, read, verify
from .frame import Frame
from .net import Model, components, mass, factors
from .metrics import measure, turn_table

N = 32
T = 4096
SEEDS = (381, 382)
ARMS = ("B", "S", "R", "J", "U", "P")
BETA = 0.5912024017512493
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


def config(seed, arm):
    torch.manual_seed(seed)
    net = Model(N, 32, 256) if arm in ("B", "S") else Frame(N, 32, seed, arm)
    pool = make(T * 4, N, seed + 100)
    # Balanced volatility classes, same order across arms.
    return net, pool.view(T, 4, N, 4), scale(pool)


def terms(net, p, u, r, w):
    x, q, a = factors(p, u)
    z = net.encoder(x, a)
    out = net.decoder(z.flatten(0, 1), True)
    return components(out, z, q, a, 0, N, u, w, r)


@torch.no_grad()
def predict(m, p, u):
    x, _, a = factors(p, u)
    z = m.encoder(x, a, x.size(1) - 1)[:, 0]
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
    N = q.size(1)
    full = n == N
    old = hit[:, : N // 8].mean(1)
    recent = hit[:, -N // 8 :].mean(1)

    def field(v):
        return float(v.mean())

    t = stats["turns"]
    row = dict(
        length=stats["length"],
        joint=stats["joint"],
        far=stats["far"],
        old=field(old),
        recent=field(recent),
        recall=t["all"]["recall"],
        one=t["one_tick"]["recall"],
        false=t["all"]["false_or_missing"],
        flat=t["flat"]["false_or_missing"],
        half_tick=stats["half_tick"],
        mae=stats["visible_errors"]["mae_bp"],
        p95=stats["visible_errors"]["p95_bp"],
        first=field(hit[:, 0]),
        other_early=field(hit[:, 1 : N // 8]),
        old_count=old.tolist(),
        right=full.tolist(),
    )
    if probe:
        grid = turn_table(
            q.numpy()[:, :, 3],
            y.numpy()[:, :, 3].round(),
            np.broadcast_to(full.numpy()[:, None], (len(q), N)),
            np.ones(len(q)),
        )
        row["grid_diagnostic"] = grid
        row["whole"] = int(hit.all(1).sum())
        row["wick"] = {}
        for f, sgn, key in [(1, 1, "upper"), (2, -1, "lower")]:
            for j in [0, 1, 2, N // 2 - 1, N - 1]:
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
    net, pool, (u, R) = config(seed, arm)

    def checks(vals):
        return hashlib.sha256(
            b"".join(x.detach().numpy().tobytes() for x in vals)
        ).hexdigest()

    start = checks(net.state_dict().values())
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0, foreach=False)
    w = mass(N)
    r = None if arm in ("B", "R") else R
    dev = make(256, N, 71123)
    hist = {}
    points = [0, 512, 1024, 2048, 3072, T]
    hashes = []
    for k in range(T + 1):
        if k:
            opt.zero_grad(set_to_none=True)
            p, length = terms(net, pool[k - 1], u, r, w)
            f = p + BETA * length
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
    extra = probe_prefix(net, dev, u)
    ablated = None
    if arm in ("J", "R"):
        net.point(True)
        ablated = assess(net, u, dev, True)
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
            beta=BETA,
            curve=hist,
            extra=extra,
            without_attention=ablated,
            parameters=sum(p.numel() for p in net.parameters()),
        ),
    )


@torch.no_grad()
def probe_prefix(net, p, u):
    by_n = {}
    lengths = (
        range(1, 33) if net.n == 32 else (1, 2, 8, 32, 95, 128, 200, 256, 384, 511, 512)
    )
    for n in lengths:
        y, k = predict(net, p[:, :n], u)
        valid = k == n
        error = (y[:, -n:] / p[:, :n]).log().abs() * 1e4
        fields = (error < 0.5) & valid[:, None, None]
        hit = fields.all(-1)
        by_n[n] = dict(
            length=float(valid.double().mean()),
            joint=float(hit.double().mean()),
            all=int(hit.all(1).sum()),
            total=len(p),
            per_field=fields.double().mean((0, 1)).tolist(),
            first=float(hit[:, 0].double().mean()),
            last=float(hit[:, -1].double().mean()),
        )
    return by_n


def decision():
    rev = verify()
    binding = read(ROOT / "configs/binding.json")
    result = {}
    for seed in SEEDS:
        small = {
            arm: read(ROOT / f"reports/20261223_cpu/{seed}-{arm}.json") for arm in ARMS
        }
        long = {
            arm: read(ROOT / f"reports/20261223_cpu/long-{seed}-{arm}.json")
            for arm in ("P", "J")
        }
        for d, steps in [(small, T), (long, 2048)]:
            assert all(
                v["commit"] == rev
                and v["arm"] == a
                and v["seed"] == seed
                and v["steps"] == steps
                for a, v in d.items()
            )
            for name in ("train", "panel", "beta", "unit", "R"):
                assert len({v[name] for v in d.values()}) == 1
            assert d["P"]["initial"] == d["J"]["initial"]
        assert long["P"]["ends"] == long["J"]["ends"]
        assert small["B"]["initial"] == small["S"]["initial"]
        assert small["R"]["initial"] == small["J"]["initial"]
        assert small["U"]["parameters"] == small["J"]["parameters"]
        assert small["B"]["model_hashes"] == binding[str(seed)]
        h = {a: v["curve"][str(T)] for a, v in small.items()}
        j, b = h["J"], h["B"]
        both = np.array(j["right"]) & np.array(b["right"])
        common = np.array(j["old_count"]) - np.array(b["old_count"])
        protected = {
            k: (j[k] - b[k]) * (-1 if k in ("flat", "false") else 1)
            for k in (
                "joint",
                "length",
                "other_early",
                "recent",
                "recall",
                "one",
                "false",
                "flat",
                "half_tick",
            )
        }
        protected["wick"] = min(j["wick"][k] - b["wick"][k] for k in b["wick"])

        # Separate from eligibility for a test of the mechanism.
        def diagnostic(v):
            return (
                v["length"] >= 0.90
                and v["joint"] >= 0.50
                and v["far"] >= 0.40
                and min(v["wick"].values()) >= 0.50
                and min(v["recall"], v["one"]) >= 0.80
                and max(v["false"], v["flat"]) <= 0.15
            )

        def gain(x, y):
            return min(x[k] - y[k] for k in ("old", "joint"))

        stress = long["J"]["curve"]["2048"]
        checks = dict(
            aligned_over_independent=gain(j, h["U"]) > 0.02,
            both_losses=min(gain(j, h["S"]), gain(h["R"], b)) > 0.02,
            old_common=bool(both.any() and common[both].mean() > 0),
            price=j["length"] >= 0.9 and j["joint"] >= 0.5 and j["far"] >= 0.4,
            wicks=min(j["wick"].values()) >= 0.5,
            turns=min(j["recall"], j["one"]) >= 0.8,
            long_signal=stress["length"] >= 0.9
            and stress["old"] > 0.02
            and min(stress["wick"].values()) >= 0.5,
        )
        result[seed] = dict(
            checks=checks,
            mechanism=all(checks.values()),
            common_n=int(both.sum()),
            common_gain=float(common[both].mean()) if both.any() else None,
            protection=protected,
            protected=min(protected.values()) >= -0.02,
            versus_point={k: j[k] - h["P"][k] for k in protected if k != "wick"},
            short_diagnostic=diagnostic(j),
            long_diagnostic=diagnostic(stress),
        )
    print(result)
    emit(
        "decision.json",
        dict(
            commit=rev,
            seeds=result,
            exploration_only=all(r["mechanism"] for r in result.values()),
            launch=False,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "decision":
        decision()
    else:
        run(int(sys.argv[1]), sys.argv[2])
