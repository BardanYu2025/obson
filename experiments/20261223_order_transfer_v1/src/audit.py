"""One bounded artificial mechanism study. No market, no GPU."""

import hashlib
import sys
import time
import torch
from torch.nn import functional as F
from .base import candle, cost, factors, mass
from .identity import CFG, ROOT, emit, read as read_json, verify
from .model import Writer, UNIT
from .paths import panel, general

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def hash_net(net):
    h = hashlib.sha256()
    for x in net.state_dict().values():
        h.update(x.cpu().numpy().tobytes())
    return h.hexdigest()


def losses(net, mode, bars, t):
    n = bars.size(1)
    length, a, p, m = net.read(net(bars, mode))
    assert (length == n).all()
    target, _ = factors(bars, UNIT)
    e = p[:, :n] - target
    delta = F.pad(cost(e[..., 3].diff(dim=1), None), (1, 0))
    term = (4 * candle(e, None) + delta) / (4 + (torch.arange(n) > 0).float())
    w = mass(n)[-1]
    price = (term * (w / w.sum())).sum(1).mean()
    held = torch.arange(len(t))
    blind = ((m[held, t] - target[held, t]) ** 2).mean()
    return price, blind


@torch.no_grad()
def decode(net, mode, p):
    n = p.size(1)
    z = net(p, mode)
    stored = torch.from_numpy(z.numpy().copy())
    length, a, full, m = net.read(stored)
    assert (length == n).all() and torch.equal(p[:, 0, 0], a.double())
    return full[:, :n], m[:, :n], stored


def means(x):
    return float(x.double().mean())


@torch.no_grad()
def challenge(net, mode, case, count, seed):
    n = 512 if case == "long" else 40
    sums = []
    batch = 2 if case == "long" else 16
    assert count % batch == 0
    for k in range(count // batch):
        p, t, s = panel(seed + k, batch, n, case)
        j = torch.arange(len(t))
        q, _ = factors(p, UNIT)
        full, m, r = decode(net, mode, p)
        qstar = q[j, t, 3]
        y = full[j, t, 3]
        b = m[j, t, 3]
        p2 = p.clone()
        p2[j, t, 3] = (
            p[j, t, 0] ** 2 / p[j, t, 3]
        )  # opposite close, identical flanks, opening and extrema
        f2, m2, r2 = decode(net, mode, p2)
        assert torch.equal(m[j, t], m2[j, t])
        flip_target, _ = factors(p2, UNIT)
        p3 = p.clone()
        p3[j, t - 1] = p[j, t - 1] * 1.01
        p3[j, t + 1] = p[j, t + 1] * 0.99
        assert torch.equal(m[j, t], decode(net, mode, p3)[1][j, t])
        # Replace target by a common neutral candle across all four exterior histories.
        p4 = p.clone()
        p4[j, t, 3] = p[j, t, 0]
        f4, m4, r4 = decode(net, mode, p4)
        assert torch.equal(m[j, t], m4[j, t])
        common = f4[j, t, 3]
        raw = r4.view(len(p), 512, 4, 2)[j, n - 1 - t, 3, 1]
        sums.append(
            torch.stack(
                [s, qstar, y, b, flip_target[j, t, 3], f2[j, t, 3], common, raw], 1
            )
        )
    s, target, y, b, opp, f2, common, raw = torch.cat(sums).double().T
    assert torch.isfinite(torch.stack((s, target, y, b, opp, f2, common, raw))).all()
    hit = b * s > 0
    mat = (s * b).reshape(-1, 4).mean(-1)
    error = (target - b).square()
    # Each fixed exterior is paired with both possible interior answers.
    return dict(
        families=count,
        signs=means(hit),
        all_four=means(hit.view(-1, 4).all(1)),
        interaction=means(mat),
        mse=means(error),
        zero_mse=means(target**2),
        blind_gain=1 - means(error) / means(target**2),
        null_mse=means((error + (opp - b) ** 2) / 2),
        null_oracle=means((target**2 + opp**2) / 2),
        full=means((y - target).abs() * UNIT < 0.5),
        flipped=means((f2 - opp).abs() * UNIT < 0.5),
        neutral=means(common.abs() * UNIT < 0.5),
        neutral_latent_interaction=means(s * raw),
        max_blind_change_bp=0.0,
    )


def turn(c):
    d = c.diff(dim=1)
    return ((d[:, :-1] > 0) & (d[:, 1:] < 0)).long() - (
        (d[:, :-1] < 0) & (d[:, 1:] > 0)
    ).long()


@torch.no_grad()
def price_test(net, mode, n):
    rows = []
    risk = []
    for k in range(8):
        p = general(CFG["ordinary_seed"] + k, 8, n)
        q, a = factors(p, UNIT)
        f, m, r = decode(net, mode, p)
        p_hat = a[:, None, None] * torch.exp(f.double() * (UNIT / 1e4))
        # No motif controls. Linear interpolation has access to exactly the same support.
        target = q[:, 2:-2, 3]
        interp = (q[:, :-4, 3] + q[:, 4:, 3]) * 0.5
        risk.append(
            [means((target - est).square()) for est in (0.0, interp, m[:, 2:-2, 3])]
        )
        bp = (p_hat / p).log().abs() * 1e4
        ok = (bp < 0.5).all(-1)
        tr, pr = turn(p[..., 3]), turn(p_hat[..., 3])
        eq = p[..., 3].diff(dim=1) == 0
        bad = eq & (p_hat[..., 3].diff(dim=1) != 0)
        h = p_hat[..., 1] < torch.maximum(p_hat[..., 0], p_hat[..., 3])
        low = p_hat[..., 2] > torch.minimum(p_hat[..., 0], p_hat[..., 3])
        # Perturb an upper and lower wick separately, measure collateral movement everywhere else.
        wick = []
        for loc in [0, n // 2, n - 1]:
            for fidx, sign in [(1, 1), (2, -1)]:
                pc = p.clone()
                pc[:, loc, fidx] += sign
                fh = decode(net, mode, pc)[0]
                dy = a[:, None, None] * torch.exp(fh.double() * (UNIT / 1e4)) - p_hat
                resp = dy[:, loc, fidx] * sign
                dy[:, loc, fidx] = 0
                wick.append(
                    ((resp >= 0.5) & (resp <= 1.5) & (dy.abs().amax((1, 2)) < 0.5))
                    .sum()
                    .item()
                )
        w = max(1, n // 8)
        rows.append(
            [
                ok.sum().item(),
                ok[:, :w].sum().item(),
                ok[:, -w:].sum().item(),
                (tr != 0).sum().item(),
                ((tr != 0) & (tr == pr)).sum().item(),
                (tr == 0).sum().item(),
                ((tr == 0) & (pr != 0)).sum().item(),
                eq.sum().item(),
                bad.sum().item(),
                (low | h).sum().item(),
                *wick,
            ]
        )
    vals = torch.tensor(rows).sum(0).tolist()
    return dict(
        blind_mse_zero_interp_net=torch.tensor(risk, dtype=torch.float64)
        .mean(0)
        .tolist(),
        count=64 * n,
        joint=vals[0] / (64 * n),
        old=vals[1] / (64 * w),
        recent=vals[2] / (64 * w),
        true_turns=vals[3],
        recall=vals[4] / vals[3],
        non_turns=vals[5],
        false=vals[6] / vals[5],
        ties=vals[7],
        broken=vals[8],
        illegal=vals[9],
        wick=[v / 64 for v in vals[10:]],
    )


def sample(seed, k):
    n = CFG["lengths"][k % 3]
    p, t, _ = panel(seed * 10000 + k, CFG["families"], n, "train")
    # Withhold the address from the model. It is used to score the blind answer only.
    return torch.cat((p, general(seed * 10000 + k + 4000, 4, n))), t


def run(seed, mode):
    rev = verify()
    assert seed in CFG["seeds"] and mode in CFG["arms"]
    start = time.monotonic()
    torch.manual_seed(seed)
    m = Writer()
    init = hash_net(m)
    batch_hash = hashlib.sha256()
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, CFG["steps"], eta_min=0.00005
    )
    trace = {}
    for k in range(CFG["steps"] + 1):
        if k:
            bars, t = sample(seed, k)
            for x in (bars, t):
                batch_hash.update(x.numpy().tobytes())
            price, blind = losses(m, mode, bars, t)
            opt.zero_grad(set_to_none=True)
            loss = price + CFG["blind_weight"] * (
                blind.detach() if mode == "plain" else blind
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
        if k in CFG["metrics_steps"]:
            stat = challenge(m, mode, "aligned", 32, CFG["hold_seed"] + 2000)
            trace[k] = stat
            print(seed, mode, k, stat["all_four"], stat["blind_gain"], flush=True)
    cases = {
        c: challenge(m, mode, c, CFG["evaluation_families"], CFG["hold_seed"])
        for c in ("aligned", "far", "absent", "decoy")
    }
    cases["long"] = challenge(m, mode, "long", 32, CFG["hold_seed"] + 3000)
    ordinary = {str(n): price_test(m, mode, n) for n in (40, 512)}
    emit(
        f"{seed}-{mode}.json",
        dict(
            commit=rev,
            seed=seed,
            mode=mode,
            price_slopes=(
                F.softplus(m.encode_price.weight) * F.softplus(m.decode_price.weight)
            )
            .detach()
            .tolist(),
            initial=init,
            params=sum(p.numel() for p in m.parameters()),
            steps=CFG["steps"],
            batches=batch_hash.hexdigest(),
            final=hash_net(m),
            trace=trace,
            cases=cases,
            ordinary=ordinary,
            seconds=time.monotonic() - start,
        ),
    )


def decide():
    rev = verify()
    rows = {}
    for seed in CFG["seeds"]:
        v = {
            k: read_json(ROOT / f"reports/20261223_cpu/{seed}-{k}.json")
            for k in CFG["arms"]
        }
        assert len({(r["initial"], r["params"], r["batches"]) for r in v.values()}) == 1
        assert all(
            r["commit"] == rev
            and r["steps"] == CFG["steps"]
            and r["mode"] == k
            and r["seed"] == seed
            for k, r in v.items()
        )
        rows[seed] = {}
        for name, row in v.items():

            def usable(case):
                c = row["cases"][case]
                return (
                    c["all_four"] >= 0.75
                    and c["blind_gain"] >= 0.5
                    and c["interaction"] >= 0.5
                    and c["all_four"] - v["plain"]["cases"][case]["all_four"] >= 0.2
                )

            def protected(n):
                p = row["ordinary"][n]
                b = v["plain"]["ordinary"][n]
                return (
                    min(p["joint"], p["old"], p["recent"]) >= 0.95
                    and p["recall"] >= 0.8
                    and p["false"] <= 0.15
                    and p["broken"] == p["illegal"] == 0
                    and min(p["wick"]) >= 0.5
                    and min(
                        [p[k] - b[k] for k in ["joint", "old", "recent", "recall"]]
                        + [b["false"] - p["false"]]
                        + [x - y for x, y in zip(p["wick"], b["wick"])]
                    )
                    >= -0.02
                )

            c = row["cases"]["aligned"]
            assert row["cases"]["absent"]["all_four"] == 0
            assert c["null_mse"] >= c["null_oracle"] - 1e-6
            rows[seed][name] = dict(
                near=usable("aligned"),
                decoy=usable("decoy"),
                long_relation=usable("long"),
                far=usable("far"),
                short=protected("40"),
                long=protected("512"),
                exceptions=min(
                    d[z]
                    for d in row["cases"].values()
                    for z in ("full", "flipped", "neutral")
                )
                >= 0.95,
            )
    ok = all(all(row["content"].values()) for row in rows.values())
    emit(
        "decision.json",
        dict(
            commit=rev,
            results=rows,
            passes_mechanism=ok,
            market=read_json(ROOT / "reports/20261223_cpu/market.json")["signals"],
            launch=False,
            question="Does content pooling transfer a learned price relation while preserving equal quotes?",
        ),
    )
    print(rows)


if __name__ == "__main__":
    if sys.argv[1] == "decision":
        decide()
    else:
        run(int(sys.argv[1]), sys.argv[2])
