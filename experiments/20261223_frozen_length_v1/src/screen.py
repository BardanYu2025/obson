"""Only artificial tensors. Neither the training pool nor a real checkpoint may be loaded."""

import hashlib
import sys
import math

import numpy as np
import torch
from .identity import ROOT, emit, read, verify, SOURCE
from .quote import QuoteNet
from .net import components, mass, factors
from .metrics import measure, turn_table

N = 512
STEPS = 5120
SEEDS = (871, 872)
ARMS = ("G", "Q")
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


def replay(seed, arm):
    assert seed in SEEDS
    net = create(seed, arm)
    # No old weights are available. Reproduce the exact artificial training stream.
    pool = data(STEPS * 2, seed + 400)
    g = torch.Generator().manual_seed(seed + 781)
    ends = torch.cat([torch.randperm(N, generator=g) for _ in range(STEPS // N)])
    u, r = scale(pool)
    w = mass(N)

    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0, foreach=False)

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
            print(seed, arm, "replay", k, flush=True)
    return net, pool, ends, u


def passes(v):
    return bool(
        v["length"] >= 0.90
        and v["joint"] >= 0.50
        and v["far"] >= 0.40
        and min(v["wick"].values()) >= 0.50
        and min(v["recall"], v["one"]) >= 0.80
        and max(v["false"], v["flat"]) <= 0.15
    )


def fixed_digest(net):
    return digest(
        *(
            v
            for k, v in net.state_dict().items()
            if not k.startswith("decoder.summary.")
        )
    )


@torch.no_grad()
def slots(net, pool, ends, u):
    data = []
    for k in range(1024):
        j = int(ends[k])
        p = pool[2 * k : 2 * k + 2, : j + 1]
        x, a = factors(p, u)
        z = net.encoder(x, a, j)[:, 0]
        v = z.reshape(2, N, 4, 2)
        v = v / v[..., 1].mean((1, 2))[:, None, None, None]
        data.append(v.flatten(-2))
    y = torch.arange(N)[None, :] <= ends[:1024, None].repeat_interleave(2, dim=0)
    return torch.cat(data, 0).reshape(-1, 8), y.flatten()


def fit(net, x, y, seed, count=4096):
    net.requires_grad_(False)
    head = net.decoder.summary
    head.requires_grad_(True)
    assert sum(t.numel() for t in net.parameters() if t.requires_grad) == 321
    # Same head class, independent start. Only raw features that the original head sees.
    torch.manual_seed(seed + 3100)
    head[0].reset_parameters()
    head[2].reset_parameters()
    opt = torch.optim.AdamW(head.parameters(), lr=0.005, weight_decay=0, foreach=False)
    g = torch.Generator().manual_seed(seed + 534)
    for i in range(count):
        k = torch.randint(len(y), (2048,), generator=g)
        logits = head(x[k]).squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y[k].float()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.00005 + 0.00495 * 0.5 * (
            1 + math.cos(math.pi * (i + 1) / count)
        )
        opt.step()


@torch.no_grad()
def evaluate(net, dev, u):
    row = assess(net, u, dev, True)
    x, a = factors(dev, u)
    z = net.encoder(x, a, N - 1)[:, 0]
    _, _, raw, _ = net.decoder(z)
    row["state_sha"] = digest(z)
    row["all_candidates_sha"] = digest(raw)
    # Forced full output is a diagnostic only, never credited to the learned reader.
    prices = (
        (z.norm(dim=1).double().log()[:, None, None] + raw.double() * (u / 1e4))
        .exp()
        .flip(1)
    )
    row["forced_diagnostic"] = measure(
        dev.numpy(), prices.numpy(), np.full(len(dev), N), np.ones(len(dev))
    )[0]["joint"]
    row["probes"] = probe_prefix(net, dev, u)
    return row


def run(seed, arm):
    rev = verify()
    assert seed in SEEDS and arm in ARMS
    parent = SOURCE[f"{seed}-{arm}"]
    net, pool, ends, u = replay(seed, arm)
    assert digest(*net.state_dict().values()) == parent["final"]
    assert (
        digest(pool) == parent["train"]
        and digest(ends) == parent["ends"]
        and u == parent["unit"]
    )
    original = fixed_digest(net)
    sets = {}
    for name, s in (("bridge", 488107), ("fresh", 650201)):
        dev = data(64, s, True)
        sets[name] = dev
        sets[name + "_tiny"] = dev + 40000
    assert digest(sets["bridge"]) == parent["panel"]
    old = {k: evaluate(net, d, u) for k, d in sets.items()}
    x, y = slots(net, pool, ends, u)
    fit(net, x, y, seed)
    assert fixed_digest(net) == original
    new = {k: evaluate(net, d, u) for k, d in sets.items()}
    for k in sets:
        for field in ("state_sha", "all_candidates_sha", "forced_diagnostic"):
            assert old[k][field] == new[k][field]
    emit(
        f"{seed}-{arm}.json",
        dict(
            commit=rev,
            arm=arm,
            seed=seed,
            parent=parent["final"],
            steps=STEPS + 4096,
            train=digest(pool),
            ends=digest(ends),
            rows=len(y),
            unit=u,
            head=digest(*net.decoder.summary.parameters()),
            frozen=original,
            before=old,
            after=new,
        ),
    )


def good(v):
    return bool(
        passes(v)
        and not v["illegal"]
        and not v["broken_links"]
        and all(t["length"] >= 0.9 and t["joint"] >= 0.5 for t in v["probes"].values())
    )


def decision():
    rev = verify()
    result = {}
    for s in SEEDS:
        for a in ARMS:
            name = f"{s}-{a}"
            v = read(ROOT / f"reports/20261223_cpu/{name}.json")
            assert (
                v["commit"] == rev
                and v["steps"] == 9216
                and v["parent"] == SOURCE[name]["final"]
            )
            check = {}
            for k, after in v["after"].items():
                before = v["before"][k]
                assert after["all_candidates_sha"] == before["all_candidates_sha"]
                gains = [
                    (after[t] - before[t]) * (-1 if t in ("false", "flat") else 1)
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
                gains += [after["wick"][i] - before["wick"][i] for i in before["wick"]]
                check[k] = (
                    good(after)
                    and min(gains) >= -0.02
                    and (
                        not k.endswith("_tiny")
                        or after["length"] - before["length"] > 0.02
                    )
                )
            result[name] = check
    print(result)
    emit(
        "decision.json",
        dict(
            commit=rev,
            results=result,
            worth_price_diagnostic=all(all(q.values()) for q in result.values()),
            launch=False,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "decision":
        decision()
    else:
        run(int(sys.argv[1]), sys.argv[2])
