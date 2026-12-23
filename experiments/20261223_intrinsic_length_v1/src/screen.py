"""Only artificial tensors. Neither the training pool nor a real checkpoint may be loaded."""

import hashlib
import sys
import math

import numpy as np
import torch
from .identity import ROOT, emit, read, verify, SOURCE, CFG
from .quote import QuoteNet
from .net import price_loss, mass, factors
from .metrics import measure, turn_table

N = 512
STEPS = 5120
SEEDS = (871, 872)
ARMS = ("G", "Q")
CODES = ("direction", "ratio", "two")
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
    ok, hard = m.decoder(frozen)
    count = ok.long().sum(1)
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


def create(seed, arm, code):
    assert seed in SEEDS and arm in ARMS and code in CODES
    torch.manual_seed(seed)
    return QuoteNet(N, 32, arm, code)


def common_digest(m):
    return digest(
        *(
            v[:1] if k.startswith("encoder.finish.") else v
            for k, v in m.state_dict().items()
        )
    )


def update_terms(net, p, j, u, w, r):
    q, a = factors(p[:, : j + 1], u)
    z = net.encoder(q, a, j)[:, 0]
    ok, est = net.decoder(z)
    if not (ok.sum(1) == j + 1).all():
        raise ValueError("Structural length error")
    return N * price_loss(est, z, q, a, j, u, w, r)


@torch.no_grad()
def all_rows(m, p, u):
    # Four paths, two relative precisions. The reader sees a single state per example.
    x, a = factors(p, u)
    hits = []
    whole = []
    support = []
    maxdiff = 0.0
    for j in range(N):
        z = m.encoder(x[:, : j + 1], a, j)[:, 0]
        z = torch.from_numpy(z.numpy().copy())
        ok, est = m.decoder(z)
        support.append(bool((ok.sum(1) == j + 1).all()))
        y = (
            (
                z.norm(dim=1).double().log()[:, None, None]
                + est[:, : j + 1].double() * (u / 1e4)
            )
            .exp()
            .flip(1)
        )
        err = 1e4 * (y / p[:, : j + 1]).log().abs()
        maxdiff = max(maxdiff, float(err.max()))
        correct = (err < 0.5).all(-1) & (ok.sum(1) == j + 1)[:, None]
        hits.append(correct.sum(1))
        whole.append(correct.all(1))
    hits = torch.stack(hits, 1)
    rates = hits.double() / torch.arange(1, N + 1)
    return dict(
        rows=len(p) * N,
        reported=all(support),
        exact_rows=torch.stack(whole, 1).sum(1).tolist(),
        joint=(hits.sum(1).double() / (N * (N + 1) // 2)).tolist(),
        weakest=rates.min(1).values.tolist(),
        worst_bp=maxdiff,
        per_prefix_hits=hits.tolist(),
    )


def run(seed, arm, code):
    rev = verify()
    net = create(seed, arm, code)
    start = common_digest(net)
    pool = data(STEPS * 2, seed + 400)
    g = torch.Generator().manual_seed(seed + 781)
    ends = torch.cat([torch.randperm(N, generator=g) for _ in range(STEPS // N)])
    u, r = scale(pool)
    parent = SOURCE[f"{seed}-{arm}"]
    assert (
        digest(pool) == parent["train"]
        and digest(ends) == parent["ends"]
        and u == parent["unit"]
    )
    w = mass(N)
    sets = {}
    for name, ident in CFG["panels"].items():
        v = data(64, ident, True)
        sets[name] = v
        sets[name + "_tiny"] = v + 40000
    assert digest(sets["bridge"]) == parent["panel"]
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
            a = assess(net, u, sets["bridge"], False)
            curve[k] = {
                t: a[t]
                for t in (
                    "length",
                    "joint",
                    "far",
                    "old",
                    "one",
                    "false",
                    "flat",
                    "illegal",
                )
                if t in a
            }
            print(
                seed, arm, code, k, round(a["joint"], 5), round(a["one"], 5), flush=True
            )
    panels = {}
    for name, v in sets.items():
        # Score actual readout, including every candidate address in the original tests.
        rec = assess(net, u, v, True)
        rec["probes"] = probe_prefix(net, v, u)
        rec["panel_sha"] = digest(v)
        panels[name] = rec
    base = sets["new"]
    selected = torch.stack(
        [base[base[:, 0, 0] == v][0] for v in (3500, 7000, 14000, 17500)]
    )
    sweep = all_rows(net, torch.cat([selected, selected + 40000]), u)
    emit(
        f"{seed}-{arm}-{code}.json",
        dict(
            commit=rev,
            steps=STEPS,
            seed=seed,
            arm=arm,
            code=code,
            parameters=sum(t.numel() for t in net.parameters()),
            initial_common=start,
            final=digest(*net.state_dict().values()),
            unit=u,
            R=r,
            train=digest(pool),
            ends=digest(ends),
            curve=curve,
            panels=panels,
            sweep=sweep,
        ),
    )


def check(v):
    return bool(
        v["length"] == 1.0
        and v["joint"] >= 0.50
        and v["far"] >= 0.40
        and min(v["wick"].values()) >= 0.50
        and min(v["recall"], v["one"]) >= 0.80
        and max(v["false"], v["flat"]) <= 0.15
        and v["broken_links"] == 0
        and v["illegal"] == 0
        and all(t["length"] == 1.0 and t["joint"] >= 0.50 for t in v["probes"].values())
    )


def protections(p, b):
    gains = [
        (p[t] - b[t]) * (-1 if t in ("false", "flat") else 1)
        for t in (
            "joint",
            "length",
            "old",
            "recent",
            "other_early",
            "half_tick",
            "recall",
            "one",
            "false",
            "flat",
        )
    ]
    gains.extend(p["wick"][k] - v for k, v in b["wick"].items())
    return min(gains)


def decision():
    rev = verify()
    result = {}
    eligible = {}
    for code in CODES:
        rec = {}
        for seed in SEEDS:
            for arm in ARMS:
                key = f"{seed}-{arm}"
                d = read(ROOT / f"reports/20261223_cpu/{key}-{code}.json")
                assert (
                    d["seed"] == seed
                    and d["arm"] == arm
                    and d["code"] == code
                    and d["commit"] == rev
                    and d["steps"] == STEPS
                )
                assert len(d["panels"]) == 6
                old = SOURCE[key]["after"]
                change = min(protections(d["panels"][k], p) for k, p in old.items())
                rec[key] = dict(
                    sweep=d["sweep"]["reported"],
                    worst_change=change,
                    protected=change >= -0.02,
                    failed=[k for k, v in d["panels"].items() if not check(v)],
                )
        result[code] = rec
        eligible[code] = all(
            v["sweep"] and v["protected"] and not v["failed"] for v in rec.values()
        )
    for seed in SEEDS:
        group = [
            read(ROOT / f"reports/20261223_cpu/{seed}-{a}-{c}.json")
            for a in ARMS
            for c in CODES
        ]
        for k in ("train", "unit", "ends", "R", "initial_common"):
            assert len({v[k] for v in group}) == 1
        for name in group[0]["panels"]:
            assert len({v["panels"][name]["panel_sha"] for v in group}) == 1
    # Unit direction without inversion is a mechanism control, never selected.
    selected = next((c for c in ("ratio", "two") if eligible[c]), None)
    print(result)
    emit(
        "decision.json",
        dict(
            commit=rev,
            results=result,
            eligible=eligible,
            selected=selected,
            worth_price_diagnostic=selected is not None,
            launch=False,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "decision":
        decision()
    else:
        run(int(sys.argv[1]), sys.argv[2], sys.argv[3])
