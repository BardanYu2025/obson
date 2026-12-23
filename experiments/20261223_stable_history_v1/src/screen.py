"""Only artificial tensors. Neither the training pool nor a real checkpoint may be loaded."""

import hashlib
import sys
import math
from .equal import calibrate, pool_close
import numpy as np
import torch
from .identity import ROOT, emit, read, verify
from .frame import Frame
from .net import components, mass, factors
from .metrics import measure, turn_table

N = 512
STEPS = 5120
SEEDS = (663, 664)
ARMS = ("F", "J", "M", "P")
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
def predict(m, p, u, cut=None):
    x, _, a = factors(p, u)
    z = m.encoder(x, a, x.size(1) - 1)[:, 0]
    frozen = torch.from_numpy(z.numpy().copy())
    scores, ok, hard, _ = m.decoder(frozen)
    count = scores.argmax(1) + 1
    log_y = frozen.norm(dim=1).double().log()[:, None, None] + hard.double() * (u / 1e4)
    y = log_y.exp().masked_fill(~ok[..., None], torch.nan).flip(1)
    return (pool_close(y, cut) if cut is not None else y), count


@torch.no_grad()
def assess(m, u, q, probe, cut=None):
    y, n = predict(m, q, u, cut)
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
        row["counts"] = stats["turns"]
        row["whole"] = int(hit.all(1).sum())
        row["wick"] = {}
        for f, sgn, key in [(1, 1, "upper"), (2, -1, "lower")]:
            for j in [0, 1, 2, N // 2 - 1, N - 2, N - 1]:
                edit = q.clone()
                edit[:, j, f] += sgn
                w, k = predict(m, edit, u, cut)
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
def probe_prefix(net, p, u, cut):
    by_n = {}
    lengths = (
        range(1, 33) if net.n == 32 else (1, 2, 8, 32, 95, 128, 200, 256, 384, 511, 512)
    )
    for n in lengths:
        y, k = predict(net, p[:, :n], u, cut)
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
    net = Frame(N, 32, seed, "J")
    if arm in ("M", "P"):
        net.point(True)
    if arm in ("P", "F"):
        for m in (net.encoder, net.decoder):
            m.basis.change.requires_grad_(False)
    return net


def update_terms(net, rows, j, u, w, r):
    x, q, a = factors(rows, u)
    z = net.encoder(x[:, : j + 1], a, j)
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
    dev = data(64, 371399, True)
    calibration = data(64, 379008)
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
    raw, reported = predict(net, calibration, u)
    fit = calibrate(raw, reported, calibration)
    cut = fit["cut"]
    paired = assess(net, u, dev, True, cut)
    extra = probe_prefix(net, dev, u, cut)
    scope = {}
    for level in sorted(dev[:, 0, 0].unique().tolist()):
        scope[int(level)] = assess(net, u, dev[dev[:, 0, 0] == level], False, cut)
    # Outside the interpolation range. Never used for fitting or selection.
    stress = dev + 40000
    tiny = assess(net, u, stress, False, cut)
    with torch.no_grad():
        drift = net.decoder.basis().double() @ net.encoder.basis().double() - torch.eye(
            N, dtype=torch.float64
        )
        spectral = float(torch.linalg.matrix_norm(drift, ord=2))
    emit(
        f"{seed}-{arm}.json",
        dict(
            seed=seed,
            arm=arm,
            steps=STEPS,
            initial=init,
            unit=u,
            R=r,
            beta=BETA,
            train=digest(pool),
            panel=digest(dev),
            calibration=digest(calibration),
            ends=digest(ends),
            commit=rev,
            final=digest(*net.state_dict().values()),
            curve=curve,
            extra=extra,
            threshold=fit,
            pooled=paired,
            by_level=scope,
            small_tick_outside=tiny,
            drift=spectral,
            parameters=sum(p.numel() for p in net.parameters()),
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
            "calibration",
            "ends",
            "unit",
            "R",
        ):
            assert len({v[k] for v in records.values()}) == 1
        raw = {a: v["curve"][str(STEPS)] for a, v in records.items()}
        fitted = {a: v["pooled"] for a, v in records.items()}

        def gains(a, b):
            return {k: raw[a][k] - raw[b][k] for k in ("joint", "old")}

        gains_by_arm = {
            a + b: gains(a, b)
            for a, b in [("F", "J"), ("P", "M"), ("F", "P"), ("J", "M")]
        }
        protect = {}
        for a in ARMS:
            v, t = fitted[a], raw[a]
            protect[a] = min(
                [
                    (v[k] - t[k]) * (-1 if k in ("false", "flat") else 1)
                    for k in (
                        "length",
                        "joint",
                        "old",
                        "other_early",
                        "recent",
                        "recall",
                        "one",
                        "false",
                        "flat",
                        "half_tick",
                    )
                ]
                + [v["wick"][k] - t["wick"][k] for k in t["wick"]]
            )
        accepted = {
            a: passes(fitted[a])
            and protect[a] >= -0.02
            and records[a]["threshold"]["cut"] is not None
            and all(
                q["length"] >= 0.90 and q["joint"] >= 0.50
                for q in records[a]["extra"].values()
            )
            for a in ARMS
        }
        stable = all(min(gains_by_arm[p].values()) > 0.02 for p in ("FJ", "PM"))
        results[seed] = dict(
            accepted=accepted,
            raw_pass={a: passes(v) for a, v in raw.items()},
            gains=gains_by_arm,
            protected=protect,
            stable=stable,
        )
    value = all(
        r["stable"] and r["accepted"]["F"] and r["accepted"]["P"]
        for r in results.values()
    )
    print(results)
    emit(
        "decision.json",
        dict(commit=rev, results=results, worth_real_diagnostic=value, launch=False),
    )


if __name__ == "__main__":
    if sys.argv[1] == "decision":
        decision()
    else:
        run(int(sys.argv[1]), sys.argv[2])
