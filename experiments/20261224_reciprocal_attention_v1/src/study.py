"""Train two shared query vectors only on artificial aggregated OHLC prices."""

import math
import sys
import time
import hashlib
from pathlib import Path
import torch
from .identity import ROOT, CFG, read, emit, sha, verify
from .parent import parent, encode, digest
from .data import walk, candles, loose, stream
from .readout import calibrate, decode
from .tree import compress, matrices, prices
from .score import grid, rival, evaluate


def pooled(x, key):
    v = x[:, :, [1, 2]]
    return ((x @ key).softmax(1) * v).sum(1)


def objective(x, y, key):
    # Same number of windows for the three lengths. Each head predicts an observed price.
    losses = []
    for n in [4, 8, 16]:
        groups = x.reshape(-1, n, 4)
        ans = y.reshape(-1, n, 4)
        hi = ans[:, :, 1].amax(1)
        lo = ans[:, :, 2].amin(1)
        losses.append((pooled(groups, key) - torch.stack([hi, lo], 1)).abs().mean())
    return torch.stack(losses).mean()


def train(base, w, key, optimizer):
    g = stream(CFG["train"])
    half = CFG["bank"] // 2
    data = torch.cat([walk(g, half, 16), candles(g, half, 16)[0]])
    z = encode(base, data)
    p = compress(z, w)
    x = torch.from_numpy(prices(p, matrices(w)))
    y = data.double() / z[:, 2, None, None].double()
    g = stream(CFG["draw"])
    schedule = hashlib.sha256()
    epoch = CFG["bank"] // CFG["batch"]
    steps = CFG["updates"]
    history = {}
    for step in range(steps):
        if step % epoch == 0:
            batch = torch.randperm(len(x), generator=g).reshape(epoch, -1)
        rows = batch[step % epoch]
        schedule.update(rows.numpy().tobytes())
        lr = (
            CFG["lr_end"]
            + (CFG["lr"] - CFG["lr_end"])
            * (1 + math.cos(math.pi * step / (steps - 1)))
            / 2
        )
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = objective(x[rows], y[rows], key)
        loss.backward()
        assert torch.isfinite(key.grad).all()
        optimizer.step()
        if (step + 1) in [1, 128, 512, 1024, 2048]:
            history[str(step + 1)] = {
                "mae": float(objective(x, y, key.detach())),
                "keys": key.detach().tolist(),
            }
    return dict(
        exposure_hash=schedule.hexdigest(),
        train_hash=hashlib.sha256(data.numpy().tobytes()).hexdigest(),
        trace=history,
    )


def judge(stats):
    g, r = stats["grid"], stats["rival"]
    protect = all(
        d["price"]["hits"] >= 0.99 * d["price"]["candles"] and d["drift"] < 1e-3
        for d in [g, r]
    )
    protect = (
        protect and r["price"]["swap_error"] < 0.5 and r["price"]["changed"] == 192
    )
    loc, first, budget = [], [], []
    for k in ["64", "128", "512"]:
        d = g[k]
        t = d["methods"]
        m = t["mean"]
        loc.append(
            m["eligible"] >= 128
            and m["joint"] >= 0.95 * m["eligible"]
            and d["mean_minus_init"] >= 0.1
            and d["ci"][0] > 0
            and d["mean_vs_hard"] >= -0.02
        )
        first.append(
            m["first_both"] >= 0.95 * m["n"]
            and m["first_both"] >= t["hard"]["first_both"] - 0.02 * m["n"]
            and m["first_both"] >= t["init"]["first_both"] + 0.1 * m["n"]
        )
        budget.append(max(m["fraction"], m["first_fraction"]) <= 0.5)
    tough = r["128"]["methods"]
    hit = tough["mean"]["all_four_exact"]
    flips = (
        hit >= 92
        and hit >= tough["hard"]["all_four_exact"] - 2
        and hit >= tough["init"]["all_four_exact"] + 10
    )
    checks = dict(
        price=bool(protect),
        locations=all(loc),
        first=all(first),
        reads=all(budget),
        swap=flips,
    )
    checks["transfer"] = all(checks.values())
    return checks


def evaluate_all(base, w, key):
    out = {}
    for k, (x, t, *addr) in [("grid", grid()), ("rival", rival())]:
        z = encode(base, x)
        p = compress(z, w)
        original = decode(z, w).numpy()
        new = prices(p, matrices(w)) * z[:, 2:3, None].numpy()
        r = evaluate(p, x, t, matrices(w), key, *addr)
        r["drift"] = float((abs(original - new) / t.numpy()[:, :, None]).max())
        r["input_hash"] = hashlib.sha256(x.numpy().tobytes()).hexdigest()
        out[k] = r
    return out


def run(path, arm, seed, action):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    start = time.monotonic()
    release = verify()
    base = parent(path, arm, seed)
    identity = digest(base)
    key = torch.nn.Parameter(torch.zeros(4, 2, dtype=torch.double))
    opt = torch.optim.AdamW([key], lr=CFG["lr"], weight_decay=0)
    dest = ROOT / "runs" / f"{arm}-{seed}.pt"
    dest.parent.mkdir(exist_ok=True)
    report = ROOT / "reports/20261224_cpu" / f"{arm}-{seed}.json"
    if action == "run":
        gen = stream(CFG["cal"])
        u = torch.cat([walk(gen, 128, 512), loose(gen, 128, 512)])
        w = calibrate(encode(base, u), u)
        log = train(base, w, key, opt)
        with dest.open("xb") as f:
            torch.save(
                dict(
                    parent=identity,
                    arm=arm,
                    seed=seed,
                    w=w,
                    key=key.detach(),
                    opt=opt.state_dict(),
                    release=release,
                ),
                f,
            )
    else:
        assert action == "replay"
        out = read(report)
        assert sha(dest) == out["sha"]
        saved = torch.load(dest, map_location="cpu", weights_only=True)
        assert (saved["release"], saved["parent"], saved["arm"], saved["seed"]) == (
            release,
            identity,
            arm,
            seed,
        )
        w = saved["w"]
        key.data.copy_(saved["key"])
        opt.load_state_dict(saved["opt"])
    assert int(opt.state[key]["step"]) == CFG["updates"]
    results = evaluate_all(base, w, key.detach().numpy())
    assert digest(base) == identity
    flags = judge(results)
    if action == "run":
        assert key.detach().tolist() == log["trace"][str(CFG["updates"])]["keys"]
        emit(
            report.name,
            dict(
                release=release,
                arm=arm,
                seed=seed,
                sha=sha(dest),
                parent=identity,
                train=log,
                results=results,
                checks=flags,
                seconds=time.monotonic() - start,
            ),
        )
    else:
        assert results == out["results"] and flags == out["checks"]
        assert (
            key.detach().tolist() == out["train"]["trace"][str(CFG["updates"])]["keys"]
        )
        emit(
            "replay-" + report.name,
            dict(release=release, report=sha(report), sha=sha(dest), replayed=True),
        )
    print(arm, seed, action, flags, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4])
