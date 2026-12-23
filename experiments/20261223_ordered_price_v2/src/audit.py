"""Paired artificial price experiments. CPU only."""

import hashlib
import sys
import time
import torch
from .identity import CFG, emit, verify, read as read_json, ROOT
from .paths import general, book
from .model import Edges, encode, read, distortion, UNIT

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def hash_net(net):
    h = hashlib.sha256()
    for x in net.state_dict().values():
        h.update(x.detach().numpy().tobytes())
    return h.hexdigest()


def batch(k, seed):
    n = CFG["lengths"][k % 2]
    key = seed * 10000 + k
    p, t, _, _ = book(key, CFG["families"], n, "train")
    w = general(key + 4000, CFG["walks"], n).float()
    return torch.cat([p, w]), t


def loss(net, arm, p, t):
    # Within each source use all 4 prices; 50% for each source.
    b = len(t)
    z = encode(net, p, arm)
    cost = distortion(z)
    selected = cost[torch.arange(b), t].mean()
    ordinary = cost[b:, 4 : p.size(1) - 4].mean()
    return (selected + ordinary) * 0.5


def average(x):
    return x.double().mean().item()


@torch.no_grad()
def replay(net, arm, p):
    z = encode(net, p, arm)
    saved = torch.from_numpy(z.numpy().copy())
    n, y = read(saved)
    assert (n == p.size(1)).all() and torch.equal(y[:, : p.size(1)], p)
    return read(saved, 0.0)[1][:, : p.size(1)]


@torch.no_grad()
def assess(net, arm, case, count, seed):
    n = {"shift": 80, "long": 512, "double": 48}.get(case, 40)
    columns = []
    b = 1 if n == 512 else min(count, 8)
    assert count % b == 0
    for k in range(count // b):
        p, t, y, v = book(seed + k, b, n, case)
        ref = p[:, 0, 0].double()
        row = torch.arange(len(t))
        ground = (ref * torch.exp(y * UNIT / 1e4)).float().double()
        other_price = (ref * torch.exp(v * UNIT / 1e4)).float().double()
        a = replay(net, arm, p)
        if case == "double":
            m2 = a[row, t + 8, 3].double()
        else:
            m2 = ref
        guess = a[row, t, 3].double()
        # The stored context at the asked position cannot see even the shape of that candle.
        p2 = p.clone()
        p2[row, t] = ref.float()[:, None]
        p2[row, t - 1] *= 1.005
        p2[row, t + 1] *= 0.995
        if k == 0:
            a2 = replay(net, arm, p2)
            assert torch.equal(a[row, t], a2[row, t])
        norm = ref * UNIT / 10000
        columns.append(
            torch.stack(
                (
                    (ground - ref) / norm,
                    (guess - ref) / norm,
                    (other_price - ref) / norm,
                    (m2 - ref) / norm,
                ),
                -1,
            )
        )
    truth, pred, other, second = torch.cat(columns).T
    good = truth * pred > 0
    sq = average((truth - pred) ** 2)
    power = average(truth**2)
    out = dict(
        families=count,
        hit_count=int(good.sum()),
        signs=average(good),
        all_eight=int(good.reshape(-1, 8).all(-1).sum()),
        mse=sq,
        flat=power,
        gain=1 - sq / power,
        max_swap_gap=float(
            (pred.reshape(-1, 4, 2).amax(1) - pred.reshape(-1, 4, 2).amin(1)).max()
        ),
        null_gain=-average(pred.square()) / power,
    )
    if case == "double":
        same = truth * other > 0
        eligible = same & ((truth.abs() - other.abs()).abs() > 0.2)
        out.update(
            second_hit=average(second * other > 0),
            graded_n=int(eligible.sum()),
            same_direction_comparison=average(
                ((pred - second) * (truth - other) > 0)[eligible]
            ),
            graded_families=int(eligible.reshape(-1, 8).any(1).sum()),
        )
    return out


def turns(x):
    d = x.diff(dim=1)
    return d[:, 1:] * d[:, :-1] < 0


@torch.no_grad()
def ordinary(net, arm, n):
    p = general(CFG["walk_seed"], 64, n).float()
    m = torch.cat([replay(net, arm, q) for q in p.split(4)])
    c = p[..., 3].double()
    half = (c[:, 2:-6] + c[:, 6:-2]) / 2
    unit = p[:, 0, 0].double()[:, None] * UNIT / 10000
    target = c[:, 4:-4]
    risks = [
        average(((target - y) / unit).square()) for y in (half, m[:, 4:-4, 3].double())
    ]
    # Each replay checks every raw FP32 value for exact equality before reporting.
    for i in (0, n // 2, n - 1):
        for field, sgn in ((1, 1), (2, -1)):
            q = p.clone()
            q[:, i, field] += sgn
            for a in q.split(4):
                replay(net, arm, a)
    return dict(
        n=n,
        checked=64 * n,
        turns=int(turns(c).sum()),
        ties=int((c.diff(dim=1) == 0).sum()),
        wick_trials=64 * 6,
        exact=True,
        interp_mse=risks[0],
        model_mse=risks[1],
        over_interp=risks[1] / risks[0],
    )


@torch.no_grad()
def prefix(net, arm):
    path = general(CFG["walk_seed"] + 100, 1, 513).float()
    for k in range(1, 514):
        p = path[:, max(0, k - 512) : k]
        replay(net, arm, p)
    return 513


def gradients(net, arm, p, t):
    z = encode(net, p, arm)
    price = read(z)[1][:, : p.size(1)]
    # A nonzero upstream derivative; test cancellation even away from zero residual.
    target = (price.sum(), loss(net, arm, p, t))
    ans = []
    for f in target:
        gs = torch.autograd.grad(f, tuple(net.parameters()))
        ans.append(sum(average(g.double().square()) * g.numel() for g in gs) ** 0.5)
    assert ans[0] == 0 and ans[1] > 0
    return ans


def run(seed, d, arm):
    rev = verify()
    assert seed in CFG["seeds"] and d in CFG["widths"] and arm in CFG["arms"]
    start = time.monotonic()
    torch.manual_seed(seed)
    net = Edges(d)
    init = hash_net(net)
    digest = hashlib.sha256()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, CFG["steps"], eta_min=0.00005
    )
    trace = {}
    grad = gradients(net, arm, *batch(1, seed))
    for k in range(CFG["steps"] + 1):
        if k:
            p, t = batch(k, seed)
            for a in (p, t):
                digest.update(a.numpy().tobytes())
            opt.zero_grad(set_to_none=True)
            f = loss(net, arm, p, t)
            f.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            sched.step()
        if k in CFG["metrics_steps"]:
            values = assess(net, arm, "short", 32, CFG["eval_seed"] + 4000)
            trace[k] = values
            print(
                seed,
                d,
                arm,
                k,
                values["all_eight"],
                round(values["gain"], 4),
                flush=True,
            )
    cases = {
        c: assess(net, arm, c, CFG["eval_families"], CFG["eval_seed"])
        for c in ("short", "shift", "decoy", "repeat", "double", "delete")
    }
    cases["long"] = assess(
        net, arm, "long", CFG["long_families"], CFG["eval_seed"] + 2000
    )
    walks = {str(n): ordinary(net, arm, n) for n in (40, 512)}
    prefixes = prefix(net, arm) if d == CFG["primary"] else 0
    emit(
        f"{seed}-{d}-{arm}.json",
        dict(
            commit=rev,
            seed=seed,
            width=d,
            arm=arm,
            initial=init,
            final=hash_net(net),
            batches=digest.hexdigest(),
            params=sum(p.numel() for p in net.parameters()),
            steps=CFG["steps"],
            gradients=grad,
            trace=trace,
            cases=cases,
            walks=walks,
            prefixes=prefixes,
            seconds=time.monotonic() - start,
        ),
    )


def decide():
    rev = verify()
    folder = ROOT / "reports/20261223_cpu"
    summary = {}
    for seed in CFG["seeds"]:
        exposure = set()
        for d in CFG["widths"]:
            init = set()
            pair = {}
            for arm in CFG["arms"]:
                item = read_json(folder / f"{seed}-{d}-{arm}.json")
                assert (
                    item["commit"],
                    item["seed"],
                    item["width"],
                    item["arm"],
                    item["steps"],
                ) == (rev, seed, d, arm, CFG["steps"])
                exposure.add(item["batches"])
                init.add(item["initial"])
                pair[arm] = item
            assert len(init) == 1
            a = pair["order"]["cases"]
            b = pair["bag"]["cases"]
            gate = {
                case: v["all_eight"] / v["families"] >= 0.9
                and v["gain"] >= 0.75
                and v["gain"] - b[case]["gain"] >= 0.5
                for case, v in a.items()
                if case in ("short", "shift", "decoy", "long", "repeat")
            }
            gate["delete"] = a["delete"]["all_eight"] == 0
            gate["comparison"] = (
                a["double"]["graded_families"] >= 32
                and a["double"]["same_direction_comparison"] >= 0.8
                and a["double"]["second_hit"] >= 0.90
            )
            gate["walk"] = all(
                v["over_interp"] <= 1.1 for v in pair["order"]["walks"].values()
            )
            gate["exact"] = all(
                v["exact"] for x in pair.values() for v in x["walks"].values()
            )
            summary[f"{seed}-{d}"] = gate
        assert len(exposure) == 1
    emit(
        "decision.json",
        dict(
            commit=rev,
            checks=summary,
            primary=CFG["primary"],
            passes_mechanism=all(
                all(summary[f"{s}-{CFG['primary']}"].values()) for s in CFG["seeds"]
            ),
            launch=False,
            market=read_json(folder / "market.json")["signal"],
        ),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["decide"]:
        decide()
    else:
        s, w, method = sys.argv[1:]
        run(int(s), int(w), method)
