"""Frozen synthetic parents only. No market loader, no CUDA or MPS."""

import json
from pathlib import Path
import sys
import torch
from model import Model, N, CONTENT
from checks import seal, sha, ensure, ROOT
from trial import walk, inputs, label
from writer import (
    CFG,
    Axis,
    assignment,
    position,
    ridge,
    standardize,
    targets,
    train_step,
    transform,
    reverse,
)

STEPS = (0, 32, 64, 96, 192, 288, 384)
COUNTS = (round(24012 * CONTENT / 4093), round(9901 * CONTENT / 4093), 4096)
WIDTH = [4 * n for n in CFG["training_spans"] for _ in range(2)]


@torch.no_grad()
def panel(seed, parent):
    ensure(sha(parent) == CFG["parents"][str(seed)], "synthetic parent only")
    model = Model()
    model.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False)
    mats = model.joint.matrices()
    rows = [
        walk(n, seed + off)
        for n, off in zip(COUNTS, (150000, 160000, 170000), strict=True)
    ]
    v = torch.cat(rows)
    z = torch.cat(
        [
            model.record(
                100 * torch.exp(a.double() / 1e4), torch.full((len(a),), N), mats
            )[:, 3:]
            for a in v.split(128)
        ]
    )
    mu, rms = standardize(z[: COUNTS[0]])
    x = (z.double() - mu) / rms
    q = v.double() / inputs(v)[-1][:, None, None]
    taught = []
    for span in CFG["training_spans"]:
        for a in position(q[:, -span:], q[:, -span:]):
            h = a - a[: COUNTS[0]].mean(0)
            taught.append(h / (h[: COUNTS[0]].square().mean() * a.shape[1] * 6).sqrt())
    y = torch.cat(taught, 1)
    torch.testing.assert_close(
        y[: COUNTS[0]], targets(q[: COUNTS[0]], CFG["training_spans"])
    )
    remote = torch.cat(position(q[:, -8:], q[:, 8:16]), 1)
    board = label(v).flatten(1).double()
    return x, y.split(COUNTS), torch.cat([remote, board], 1).split(COUNTS)


def regress(x, y, t, penalty=None):
    mu = x.mean(0)
    avg = y.mean(0)
    w, stats = ridge(x - mu, y - avg, penalty)
    return (t - mu) @ w + avg, (x - mu) @ w + avg, w, stats


@torch.no_grad()
def score(layer, x, y, questions, ids, start):
    mats = layer.matrices()
    z = transform(x, mats).float().double()
    drift = ((reverse(z, mats) - x).norm(dim=1) / x.norm(dim=1)).max()
    ensure(drift < 1e-5, "roundtrip")
    a, b, c = z.split(COUNTS)
    target = y[0][ids]
    unseen, fit, w, info = regress(a, target, c, CFG["ridge"])
    train = (fit - target).square().sum() / len(a)
    terms = [float(t.sum() / len(c)) for t in (unseen - y[2]).square().split(WIDTH, 1)]
    pred, _, _, _ = regress(b, questions[1], c)
    ref = questions[2]
    err = (pred - ref).split((32, 32, 16), 1)
    null = (ref - questions[1].mean(0)).split((32, 32, 16), 1)
    rank, distance = [
        float(err[i].square().sum() / null[i].square().sum()) for i in (0, 1)
    ]
    p, t = pred[:, -16:], ref[:, -16:]
    ba = sum(float((p[t == k] * k > 0).double().mean()) for k in (-1, 1)) / 2
    return dict(
        train=float(train),
        objective=float(train + CFG["ridge"] * w.square().sum()),
        evaluation=sum(terms),
        six=terms,
        remote=(rank + distance) / 2,
        board=ba,
        rel_movement=float((layer.weights - start).norm() / start.norm()),
        inverse=float(drift),
        **info,
    )


def run(data, seed, arm, period):
    x, y, questions = data
    ids = assignment(COUNTS[0], seed, arm)
    layer = Axis(CONTENT, seed)
    layer.initialize()
    start = layer.weights.detach().clone()
    opt = torch.optim.Adam(layer.parameters(), lr=0.003, foreach=False)
    CFG.update(epochs=period, lr=0.003)
    trajectory = {}
    for step in range(385):
        if step:
            if step > period:
                CFG.update(epochs=384, lr=CFG["min_lr"])
            log = train_step(layer, opt, x[: COUNTS[0]], y[0][ids], step, arm)
            if step - 1 in STEPS:
                ensure(
                    abs(log["loss"] - trajectory[step - 1]["objective"]) < 1e-9,
                    "pre/post mismatch",
                )
        if step in STEPS:
            r = score(layer, x, y, questions, ids, start)
            if step:
                r["lr"] = log["lr"]
            trajectory[step] = r
            print(
                seed,
                arm,
                period,
                step,
                *[
                    round(r[k], 6)
                    for k in ("objective", "evaluation", "remote", "board")
                ],
                flush=True,
            )
    return trajectory


def main(folder):
    release = seal()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    where = ROOT / "runs"
    where.mkdir(exist_ok=True)
    for s in (1811, 1812):
        data = panel(s, folder / str(s) / "parent.pt")
        out = {}
        for arm in ["trained", "shuffled"]:
            a, b = [run(data, s, arm, p) for p in (96, 384)]
            ensure(a[0] == b[0], "initial score")
            out[arm] = dict(floor=a, slow=b)
        with (where / f"{s}.json").open("x") as f:
            json.dump(
                dict(seed=s, release=release, counts=COUNTS, curves=out),
                f,
                allow_nan=False,
                indent=2,
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
