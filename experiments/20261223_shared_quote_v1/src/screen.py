"""Only artificial tensors. Neither the training pool nor a real checkpoint may be loaded."""

import hashlib
import sys
import math

import numpy as np
import torch
from .identity import ROOT, emit, read, verify
from .quote import QuoteNet
from .net import components, mass, factors
from .metrics import measure, turn_table

N = 512
STEPS = 5120
SEEDS = (871, 872)
ARMS = ("G", "L", "Q")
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


@torch.no_grad()
def predict(m, p, u):
    x, a = factors(p, u)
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
        o, h, lw, c = y.unbind(-1)
        row["illegal"] = int(
            ((torch.maximum(o, c) > h) | (torch.minimum(o, c) < lw)).sum()
        )
        eq = (q[..., 3].diff(dim=1) == 0) & full[:, None]
        pred = y[..., 3].diff(dim=1)
        row["flat_links"] = int(eq.sum())
        row["broken_links"] = int(((pred != 0) & eq).sum())
        row["missed_moves"] = int(((pred == 0) & (~eq) & full[:, None]).sum())
        grid = turn_table(
            q.numpy()[:, :, 3],
            y.numpy()[:, :, 3].round(),
            np.broadcast_to(full.numpy()[:, None], (len(q), N)),
            np.ones(len(q)),
        )
        row["grid_diagnostic"] = grid
        row["counts"] = stats["turns"]
        row["whole"] = int(hit.all(1).sum())
        row["wick"] = {}
        for f, sgn, key in [(1, 1, "upper"), (2, -1, "lower")]:
            for j in [0, 1, 2, N // 2 - 1, N - 2, N - 1]:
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


def digest(*vals):
    return hashlib.sha256(
        b"".join(t.detach().numpy().tobytes() for t in vals)
    ).hexdigest()


def data(rows, seed, held=False):
    # Independent of the four amplitude classes. A tick remains 1 in raw units.
    levels = torch.tensor(
        [3500, 7000, 14000, 17500] if held else [2500, 5000, 10000, 20000]
    )
    assert rows % 16 == 0
    p = make(rows, N, seed)
    base = levels[(torch.arange(rows) // 4) % 4]
    p += base[:, None, None] - 5000
    assert p.min() > 1
    g = torch.Generator().manual_seed(seed + 200)
    return p[torch.randperm(rows, generator=g)]


def create(seed, arm):
    assert arm in ARMS
    torch.manual_seed(seed)
    return QuoteNet(N, 32, arm)


def update_terms(net, rows, j, u, w, r):
    q, a = factors(rows, u)
    z = net.encoder(q[:, : j + 1], a, j)
    out = net.decoder(z[:, 0], True)
    p, length = components(out, z, q, a, j, N, u, w, r)
    return N * (p + BETA * length)


def run(seed, arm):
    rev = verify()
    assert seed in SEEDS
    net = create(seed, arm)
    init = digest(*net.state_dict().values())
    pool = data(STEPS * 2, seed + 400)
    g = torch.Generator().manual_seed(seed + 781)
    ends = torch.cat([torch.randperm(N, generator=g) for _ in range(STEPS // N)])
    u, r = scale(pool)
    w = mass(N)
    dev = data(64, 488107, True)

    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0, foreach=False)
    curve = {}
    for k in range(STEPS + 1):
        if k:
            opt.zero_grad(set_to_none=True)
            j = int(ends[k - 1])
            loss = update_terms(net, pool[2 * k - 2 : 2 * k], j, u, w, r)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.param_groups[0]["lr"] = 0.00005 + 0.00195 * 0.5 * (
                1 + math.cos(math.pi * k / STEPS)
            )
            opt.step()
        if k % 1024 == 0 or k == 512:
            curve[k] = assess(net, u, dev, k == STEPS)
            print(
                seed,
                arm,
                k,
                *[
                    round(curve[k][a], 4)
                    for a in ("length", "joint", "old", "recall", "flat")
                ],
                flush=True,
            )
    extra = probe_prefix(net, dev, u)
    stress = assess(net, u, dev + 40000, True)
    model_digest = digest(*net.state_dict().values())
    zero_context = None
    if arm != "Q":
        net.encoder.arm = "Q"
        zero_context = assess(net, u, dev, False)
    emit(
        f"{seed}-{arm}.json",
        dict(
            commit=rev,
            seed=seed,
            arm=arm,
            initial=init,
            steps=STEPS,
            unit=u,
            R=r,
            beta=BETA,
            train=digest(pool),
            panel=digest(dev),
            ends=digest(ends),
            final=model_digest,
            curve=curve,
            extra=extra,
            tiny=stress,
            no_context=zero_context,
            parameters=sum(v.numel() for v in net.parameters()),
        ),
    )


def passes(v):
    return bool(
        v["length"] >= 0.90
        and v["joint"] >= 0.50
        and v["far"] >= 0.40
        and min(v["wick"].values()) >= 0.50
        and min(v["recall"], v["one"]) >= 0.80
        and max(v["false"], v["flat"]) <= 0.15
    )


def decision():
    rev = verify()
    results = {}
    for seed in SEEDS:
        records = {
            arm: read(ROOT / f"reports/20261223_cpu/{seed}-{arm}.json") for arm in ARMS
        }
        assert all(
            v["commit"] == rev
            and v["arm"] == a
            and v["seed"] == seed
            and v["steps"] == STEPS
            for a, v in records.items()
        )
        for k in (
            "initial",
            "train",
            "panel",
            "beta",
            "ends",
            "unit",
            "R",
            "parameters",
        ):
            assert len({v[k] for v in records.values()}) == 1
        res = {}
        for a, v in records.items():
            raw = v["curve"][str(STEPS)]
            tiny = v["tiny"]
            res[a] = dict(
                main=passes(raw),
                small=passes(tiny),
                legal=raw["illegal"] == tiny["illegal"] == 0,
                prefix=all(
                    t["length"] >= 0.90 and t["joint"] >= 0.50
                    for t in v["extra"].values()
                ),
                plateaus=max(raw["broken_links"], tiny["broken_links"]) == 0,
            )
        results[seed] = res
    primary = all(all(r[a].values()) for r in results.values() for a in ("G", "Q"))
    print(results)
    emit(
        "decision.json",
        dict(commit=rev, results=results, worth_price_diagnostic=primary, launch=False),
    )


if __name__ == "__main__":
    if sys.argv[1] == "decision":
        decision()
    else:
        run(int(sys.argv[1]), sys.argv[2])
