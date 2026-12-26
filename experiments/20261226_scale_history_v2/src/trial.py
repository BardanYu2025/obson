"""Only artificial sequences, no external training samples or weights."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn

from .model import Model, N, CONTENT, relative

PRE = 2048
STEPS = 1024
BS = 12
SEEDS = (1205, 1206)


def gen(n, seed):
    # Continuous prices in log bp. Four regimes of variable pace. Flat bodies and gaps allowed.
    rng = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.rand(*shape, generator=rng)

    def integer(low, high):
        return torch.randint(low, high, (n, N), generator=rng)

    def persist(v):
        return v.repeat_interleave(N // 4, dim=1)

    drift = persist(torch.randint(-1, 2, (n, 4), generator=rng))
    pace = persist((rnd(n, 4) * 2 - 1).exp())
    factor = pace * (rnd(n, 1) * 2 - 1).exp()
    body = (drift + integer(-2, 3)) * factor
    gap = integer(-2, 3) * (integer(0, 8) == 0) * factor
    gap[:, 0] = 0
    c = (gap + body).double().cumsum(1)
    o = c - body
    h = torch.maximum(o, c) + integer(0, 4) * factor
    l = torch.minimum(o, c) - integer(0, 4) * factor
    return torch.stack((o, h, l, c), -1)


def raw(log):
    return 1000 * (log.double() / 1e4).exp()


def norm(log):
    return relative(raw(log), torch.full((len(log),), N))


def questions(log):
    d = log[:, :, 1] - log[:, :, 2]
    d[:, 1:] += (log[:, 1:, 0] - log[:, :-1, 3]).abs()
    cum = d.flip(1).cumsum(1)
    s = cum[:, -1:] / N
    if not (s > 0).all():
        raise ValueError("no activity")
    move = torch.diff(log[:, :, 3], dim=1, prepend=log[:, :1, 0]).flip(1).cumsum(1)
    k = torch.arange(1, N).view(1, -1)
    ix = torch.searchsorted(cum, (s * k).contiguous())
    time = (ix + 1 - k).double()
    value = (move.gather(1, ix) - move[:, :-1]) / s
    return torch.stack([time, value], 1).float()


def transfer(log):
    # Untrained questions. Only closes, no invented high/low order.
    def swings(c):
        up = (c - c.cummin(1).values).amax(1)
        down = (c.cummax(1).values - c).amax(1)
        return torch.stack([up, down], 1)

    c = log[:, :, 3]
    body = (c - log[:, :, 0]).abs()
    return {
        "swings": torch.cat([swings(c), swings(c[:, : N // 2])], 1),
        "late_minus_early_body": (body[:, N // 2 :].sum(1) - body[:, : N // 2].sum(1))[
            :, None
        ],
    }


def price(net, x, valid, mats):
    z = net.joint.pack(net.hidden(x, valid), mats)
    y = net.decode(z, mats, valid)
    e = y - x
    return (e.abs().sum() + (e[..., 1:] - e[..., :1]).abs().sum()) / (
        len(x) * (N * 7 - 1)
    ), z


def checksum(net):
    b = hashlib.sha256()
    for x in net.state_dict().values():
        b.update(x.detach().contiguous().numpy().tobytes())
    return b.hexdigest()


def step(net, opt, rows, lr, extra=None):
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    x, v, _, _ = norm(rows)
    p, z = price(net, x, v, net.joint.matrices())
    stats = [p.item()]
    loss = p
    if extra is not None:
        head, hop, rms, weight, active = extra
        hop.zero_grad(set_to_none=True)
        pred = head(z if active else z.detach()).reshape(len(z), 2, N - 1)
        y = questions(rows) / rms
        aux = (pred - y).square().mean((0, 2))
        loss = loss + weight * aux.mean()
        stats += aux.tolist()
    loss.backward()
    for g in net.groups():
        torch.nn.utils.clip_grad_norm_(g, 1.0, error_if_nonfinite=True)
    if extra is not None:
        # identical head objective and optimiser, gradient into content is the sole switch
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        hop.step()
    opt.step()
    return stats


def calibrate(net, head, rms, data):
    # Set the strength once on training data using the gradient w.r.t. content.
    ps, gs = [], []
    for rows in data.reshape(-1, BS, N, 4)[:16]:
        x, v, _, _ = norm(rows)
        p, z = price(net, x, v, net.joint.matrices())
        aux = (
            (head(z).reshape(len(z), 2, N - 1) - questions(rows) / rms).square().mean()
        )
        ps.append(float(torch.autograd.grad(p, z)[0].norm()))
        gs.append(float(torch.autograd.grad(aux, z)[0].norm()))
    p, g = torch.tensor([ps, gs]).median(1).values.tolist()
    if not (p > 0 and g > 0):
        raise ValueError("inactive gradient")
    return dict(price=p, aux=g, weight=0.25 * p / g)


def decoded_state(net, log):
    mats = net.joint.matrices()
    states = []
    outputs = []
    for b in log.split(64):
        q = raw(b)
        z = net.record(q, torch.full((len(q),), N), mats)
        # Read a newly materialized buffer. The decoder never sees input labels.
        z = torch.frombuffer(
            bytearray(z.contiguous().numpy().tobytes()), dtype=torch.float32
        ).reshape(len(q), -1)
        recovered = net.recover(z, mats, w=N)
        states.append(z)
        outputs.append(1e4 * (recovered / 1000).log())
    return torch.cat(states).double(), torch.cat(outputs)


def linear(a, b, y):
    # Center in calibration, one global trace-normalized ridge penalty for all readers.
    a, b, y = a.double(), b.double(), y.double()
    m, mu = a.mean(0), y.mean(0)
    x = a - m
    gram = x.T @ x
    scale = gram.trace() * 0.001
    return (b - m) @ torch.linalg.solve(
        gram + torch.eye(len(gram), dtype=torch.double) * scale, x.T @ (y - mu)
    ) + mu


def budget_query(log, out, scale, answers):
    # No unrounded price inputs to the reader. True quotes compute target and grid limit only.
    budget = 40.0

    def table(x):
        d = x[:, :, 1] - x[:, :, 2]
        d[:, 1:] += (x[:, 1:, 0] - x[:, :-1, 3]).abs()
        path = torch.diff(x[:, :, 3], dim=1, prepend=x[:, :1, 0]).flip(1).cumsum(1)
        total = d.flip(1).cumsum(1)
        k = (total < budget).sum(1).clamp_max(N - 1)
        return total, path, k

    total, actual, target = table(log)
    _, path, decoded = table(out)
    s = scale.flatten()
    take = (total[:, -1] >= budget) & (budget <= s * N)
    index = take.nonzero().flatten()
    t = target[index]
    expected = actual[index, t]

    def err(i, y):
        return dict(
            mae_time=(i - t).abs().double().mean().item(),
            mae_bp=(y - expected).abs().mean().item(),
        )

    j = torch.round(budget / s[index]).long().clamp(1, N) - 1
    a = torch.nn.functional.pad(answers, (0, 1))
    q = questions(log).double()
    g = torch.nn.functional.pad(q, (0, 1))
    return dict(
        n=len(index),
        using_decoder_plus_reader=err(
            j + a[index, 0, j], path[index, j] + s[index] * a[index, 1, j]
        ),
        scale_plus_uniform_time=err(j, path[index, j]),
        decoded_then_arithmetic=err(decoded[index], path[index, decoded[index]]),
        perfect_grid_reader=err(
            j + g[index, 0, j], actual[index, j] + s[index] * g[index, 1, j]
        ),
    )


def price_scores(log, y):
    e = (log - y).abs()

    def turns(x):
        d = torch.diff(x[:, :, 3])
        return (d[:, :-1] > 0).int() * (d[:, 1:] < 0).int() - (d[:, :-1] < 0).int() * (
            d[:, 1:] > 0
        ).int()

    t, r = turns(log), turns(y)
    return dict(
        mae=e.mean().item(),
        old=e[:, : N // 4].mean().item(),
        recent=e[:, -N // 4 :].mean().item(),
        joint=float((e.amax(-1) < 0.5).double().mean()),
        recall=float((r[t != 0] == t[t != 0]).double().mean()),
        false=float((r[t == 0] != 0).double().mean()),
    )


@torch.no_grad()
def evaluate(net, cal, ev):
    za, _ = decoded_state(net, cal)
    zb, out = decoded_state(net, ev)
    xa, xb = norm(cal)[0].flatten(1), norm(ev)[0].flatten(1)
    s = zb[:, 2:3]
    a, b = za[:, 3:], zb[:, 3:]
    result = {"price": price_scores(ev, out)}
    # Fixed physical unit change acting on log returns, independently recomputed.
    scaled, _ = decoded_state(net, 2 * ev[:128])
    result["doubled"] = dict(
        max_abs_content=float((scaled[:, 3:] - b[:128]).abs().max()),
        max_abs_scale=float((scaled[:, 2] - 2 * s[:128, 0]).abs().max()),
    )
    qa, qb = questions(cal), questions(ev).double()
    fresh = linear(a, b, qa.flatten(1)).reshape_as(qb)
    q0 = linear(xa, xb, qa.flatten(1)).reshape_as(qb)
    result["same_task"] = {
        "energy": qb.square().mean((0, 2)).tolist(),
        "error": (fresh - qb).square().mean((0, 2)).tolist(),
        "raw_error": (q0 - qb).square().mean((0, 2)).tolist(),
    }
    result["budget_40"] = budget_query(ev, out, s, fresh)
    src, tgt, dec = transfer(cal), transfer(ev), transfer(out)
    for k, y in tgt.items():
        train = src[k] / za[:, 2:3]
        reference = linear(xa, xb, train)
        pred = linear(a, b, train)

        def mse(x):
            return ((x - y) ** 2).mean().item()

        result[k] = dict(
            mse=mse(pred * s),
            no_scale=mse(pred * za[:, 2].mean()),
            wrong_scale=mse(pred * s.roll(1, 0)),
            raw=mse(reference * s),
            decoded=mse(dec[k]),
            scale_only=mse(train.mean(0) * s),
            normalized_mse=(pred - y / s).square().mean().item(),
        )
    return result


def decide(base, a, b):
    pa, pb, pp = [v["price"] for v in (a, b, base)]
    price = all(pb[k] <= 1.05 * min(pa[k], pp[k]) for k in ["mae", "old", "recent"])
    protect = (
        price
        and all(pb[k] >= max(pa[k], pp[k]) - 0.005 for k in ["joint", "recall"])
        and pb["false"] <= min(pa["false"], pp["false"]) + 0.005
    )
    same = [
        b["same_task"]["error"][j] <= 0.95 * a["same_task"]["error"][j]
        and b["same_task"]["error"][j] < b["same_task"]["energy"][j]
        for j in range(2)
    ]
    new = {}
    for k in ["swings", "late_minus_early_body"]:
        new[k] = (
            b[k]["mse"] <= 0.95 * min(a[k]["mse"], b[k]["raw"])
            and b[k]["mse"] < min(b[k]["scale_only"], b[k]["wrong_scale"])
            and b[k]["normalized_mse"] < a[k]["normalized_mse"]
        )
    return dict(
        protection=protect,
        price_mae=price,
        task=same,
        transfer=new,
        candidate=protect and all(same) and all(new.values()),
    )


def run(seed, folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    net = Model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.01)
    pre = gen(BS * PRE, seed * 100 + 1)
    cal = gen(1536, 731801)
    ev = gen(2048, 731802)
    extra = gen(BS * STEPS, seed * 100 + 2)
    log = []
    for j, rows in enumerate(pre.split(BS)):
        lr = (0.0001 + 0.0014 * (1 + math.cos(math.pi * j / (PRE - 1))) / 2) * min(
            1.0, (j + 1) / 64
        )
        loss = step(net, opt, rows, lr)
        if (j + 1) % 512 == 0:
            log.append(loss)
            print(seed, "price", j + 1, loss, flush=True)
    initial = checksum(net)
    parent = evaluate(net, cal, ev)
    head = nn.Linear(CONTENT, 2 * (N - 1))
    rms = questions(extra[: BS * 16]).square().mean((0, 2), keepdim=True).sqrt()
    fixed = calibrate(net, head, rms, extra)
    meta = dict(
        seed=seed,
        parent=parent,
        init=initial,
        head=checksum(head),
        fixed=fixed,
        pre_last_batches=log,
        examples=hashlib.sha256(extra.numpy().tobytes()).hexdigest(),
        scales=rms.flatten().tolist(),
        params=sum(p.numel() for p in net.parameters()),
    )
    for name in ("stop", "joint"):
        m, op, h = copy.deepcopy((net, opt, head))
        assert checksum(m) == initial and checksum(h) == meta["head"]
        assert [id(x) for x in op.param_groups[0]["params"]] == [
            id(x) for x in m.parameters()
        ]
        hop = torch.optim.AdamW(h.parameters(), lr=0.003, weight_decay=0.01)
        trace = []
        batch = []
        for j, rows in enumerate(extra.split(BS)):
            lr = 0.00002 + 0.00018 * (1 + math.cos(math.pi * j / (STEPS - 1))) / 2
            batch.append(
                step(m, op, rows, lr, (h, hop, rms, fixed["weight"], name == "joint"))
            )
            if (j + 1) % 256 == 0:
                trace.append(torch.tensor(batch).mean(0).tolist())
                batch = []
                print(seed, name, j + 1, trace[-1], flush=True)
        target = folder / (name + ".pt")
        torch.save(
            dict(
                net=m.state_dict(),
                opt=op.state_dict(),
                head=h.state_dict(),
                hop=hop.state_dict(),
            ),
            target,
        )
        restored = Model()
        restored.load_state_dict(
            torch.load(target, map_location="cpu", weights_only=True)["net"]
        )
        assert checksum(m) == checksum(restored)
        scores = evaluate(restored, cal, ev)
        meta[name] = dict(
            **scores,
            trace=trace,
            weights=checksum(m),
            archive=hashlib.sha256(target.read_bytes()).hexdigest(),
        )
    meta["decision"] = decide(parent, meta["stop"], meta["joint"])
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "runs" / str(args.seed)
    root.mkdir(parents=True, exist_ok=False)
    stats = run(args.seed, root)
    (root / "results.json").write_text(
        json.dumps(stats, allow_nan=False, indent=2) + "\n"
    )
    print(args.seed, stats["decision"])
