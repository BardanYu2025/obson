"""Small synthetic training gate. All labels and all inputs in this file are artificial."""

import json
import hashlib
import sys
from pathlib import Path
import torch as t
from torch.nn import functional as F
from .net import Encoder, Decoder, loss

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/20261223_cpu"
N = 16
D = 128
WIDTH = 32
STEPS = 1536
B = 8
M = 24
CUTS = [0, 128, 384, 768, 1152, 1536]
ARMS = ["price", "joint", "shuffled"]
SEEDS = [381, 382]


def maker(seed):
    return t.Generator().manual_seed(seed)


def draw(size, rng):
    # Smooth and rough motions; no supplied class. All quoted coordinates in log bp.
    def norm(k):
        return t.randn(size, k, generator=rng)

    r = 0.7 * norm(N) + 0.5 * norm(4).repeat_interleave(4, 1) + 0.16 * norm(1)
    o = t.cat([t.zeros(size, 1), r[:, :-1].cumsum(1)], 1)
    o[:, 1:] += 0.18 * norm(N - 1)
    c = r.cumsum(1)
    u = 0.38 * norm(N).abs()
    l = 0.38 * norm(N).abs()
    q = t.stack([o, t.maximum(o, c) + u, t.minimum(o, c) - l, c], 2)
    x = t.stack([o, c, u, l], 2)
    a = 100 + 20 * t.rand(size, generator=rng)
    return x, q, a


def windows(n=16):
    # All strictly multi-bar contiguous intervals; no selection by data.
    return t.triu_indices(n, n, offset=1)


def merge(q, ij):
    a, b = ij
    k = t.arange(q.size(1))[None, :]
    mask = (a[:, None] <= k) & (k <= b[:, None])
    hi = q[:, None, :, 1].masked_fill(~mask, -t.inf).amax(-1)
    lo = q[:, None, :, 2].masked_fill(~mask, t.inf).amin(-1)
    o, c = q[:, a, 0], q[:, b, 3]
    # Only the two nonlinear coordinates of the merged OHLC.
    return t.cat([hi - t.maximum(o, c), t.minimum(o, c) - lo], 1)


def predict(bank, labels, query):
    mu = bank.mean(0)
    h = bank - mu
    y = labels - labels.mean(0)
    coef = h.T @ t.linalg.solve(h @ h.T + 0.1 * t.eye(len(h)), y)
    return (query - mu) @ coef + labels.mean(0)


def batchloss(net, data):
    enc, dec = net
    x, q, a = data
    saved = enc(x[:B], a[:B])
    v = F.normalize(saved[:, -1], dim=1)
    result = dec(saved.flatten(0, 1))
    main, length = loss(result, q[:B], a[:B], saved)
    with t.no_grad():
        bank = F.normalize(enc(x[B:], a[B:], False)[:, 0], dim=1)
        y = merge(q, windows())
    yq, ys = y[:B], y[B:]
    est = predict(bank, t.cat([ys, ys.roll(1, 0)], 1), v)
    good, wrong = est.chunk(2, 1)
    return t.stack(
        [main, length, ((good - yq) ** 2).mean(), ((wrong - yq) ** 2).mean()]
    )


def build(seed):
    t.manual_seed(seed)
    return t.nn.ModuleList([Encoder(N, WIDTH, D), Decoder(N, WIDTH, D)])


def fingerprint(net):
    digest = hashlib.sha256()
    for x in net.state_dict().values():
        digest.update(x.detach().numpy().tobytes())
    return digest.hexdigest()


def grad(val, enc):
    return t.cat(
        [
            g.flatten()
            for g in t.autograd.grad(val, tuple(enc.parameters()), retain_graph=True)
        ]
    )


def calibrate():
    raw = []
    for seed in SEEDS:
        net = build(seed)
        rng = maker(seed + 100)
        for _ in range(6):
            vals = batchloss(net, draw(B + M, rng))
            raw.append(t.stack([grad(val, net[0]) for val in vals[:3]]))
    g = t.stack(raw)
    norms = g.norm(dim=2).median(0).values
    assert norms.min() > 1.0e-6 and t.isfinite(norms).all()
    beta = norms[0] / norms[1]
    lam = (g[:, 0] + beta * g[:, 1]).norm(dim=1).median() / (4 * norms[2])
    return dict(beta=beta.item(), lam=lam.item(), medians=norms.tolist())


def targets(q):
    c = q[:, :, 3]
    h, l = c.argmax(1), c.argmin(1)
    b = c - (c[:, 0:1] + t.linspace(0, 1, N) * (c[:, -1:] - c[:, :1]))
    d = c.diff(dim=1)
    return t.stack(
        [
            (h < l).float(),
            (b[:, 1:-1] > 0).float().mean(1),
            (d[:, 1:] * d[:, :-1] < 0).float().mean(1),
        ],
        1,
    )


def probe(v, labels):
    return (
        ((predict(v[:128], labels[:128], v[128:]) - labels[128:]) ** 2).mean(0).tolist()
    )


@t.no_grad()
def evaluate(net):
    enc, dec = net
    x, q, a = draw(1152, maker(1027))
    v = F.normalize(enc(x, a, False)[:, 0], dim=1)
    targets0 = targets(q)
    y = merge(q, windows())
    merged = ((predict(v[:128], y[:128], v[128:]) - y[128:]) ** 2).mean()
    raw = F.normalize(q.flatten(1), dim=1)
    z = enc(x[:192], a[:192])
    s, ok, hard, _ = dec(z.flatten(0, 1))
    m = t.arange(N)
    truth = m.expand(len(z), -1).flatten()
    pred = s.argmax(1)
    exact = pred == truth
    # Metrics on hard predictions. Missing bars count as failures, not zeros.
    h = hard.reshape(len(z), N, N, 4)[:, m[:, None], (m[:, None] - m).clamp_min(0)]
    h = h + t.log(z.norm(dim=2) / a[: len(z), None])[:, :, None, None] * 10000
    err = (h - q[: len(z), None]).abs()
    present = (m[None, None, :] <= m[None, :, None]) & (
        (m[:, None] - m) <= pred.reshape(-1, N, 1)
    )
    valid = (m <= m[:, None]).expand(len(z), -1, -1)
    hit = present & (err.amax(-1) < 0.5)
    success = hit & exact.reshape(-1, N, 1)
    far = valid & ((m[:, None] - m) >= N // 2)

    def turn(c):
        d = c.diff(dim=1)
        return d[:, 1:] * d[:, :-1] < 0

    keep = present[:, -1, :-2]
    p = turn(h[:, -1, :, 3]) & keep
    r = turn(q[: len(z), :, 3])
    return dict(
        length=exact.float().mean().item(),
        full_len=exact.reshape(-1, N)[:, -1].float().mean().item(),
        coverage=present.sum().item() / valid.sum().item(),
        joint=success.sum().item() / valid.sum().item(),
        far=success[far].float().mean().item(),
        mae_present=err[present].mean().item(),
        recall=(p & r).sum().item() / r.sum().item(),
        false=(p & ~r).sum().item() / (~r).sum().item(),
        read=probe(v, targets0),
        raw=probe(raw, targets0),
        merged=merged.item(),
    )


def run(seed, arm):
    assert arm in ARMS and seed in SEEDS
    t.set_num_threads(1)
    cfg = json.loads((OUT / "calibration.json").read_text())
    beta, lam = cfg["beta"], cfg["lam"]
    net = build(seed)
    init = fingerprint(net)
    optimizer = t.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0)
    schedule = t.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=0.00005)
    rng = maker(seed + 1000)
    stream = hashlib.sha256()
    metrics = {0: evaluate(net)}
    hist = []
    for step in range(1, STEPS + 1):
        inputs = draw(B + M, rng)
        for val in inputs:
            stream.update(val.numpy().tobytes())
        optimizer.zero_grad(set_to_none=True)
        vals = batchloss(net, inputs)
        price = vals[0] + beta * vals[1]
        coeff = t.tensor([1.0, beta, lam * (arm == "joint"), lam * (arm == "shuffled")])
        objective = coeff @ vals
        if step == 1 or step in CUTS:
            g = t.stack(
                [grad(v, net[0]) for v in (price, lam * vals[2], lam * vals[3])]
            )
            hist.append(
                dict(
                    step=step,
                    norm=g.norm(dim=1).tolist(),
                    cos=F.cosine_similarity(g[0:1], g[1:], dim=1).tolist(),
                )
            )
        objective.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in CUTS:
            metrics[step] = evaluate(net)
            print(
                seed,
                arm,
                step,
                metrics[step]["length"],
                metrics[step]["joint"],
                metrics[step]["read"],
                flush=True,
            )
    record(
        f"{arm}-{seed}",
        dict(
            seed=seed,
            arm=arm,
            initial=init,
            stream=stream.hexdigest(),
            final=fingerprint(net),
            metrics=metrics,
            grads=hist,
        ),
    )


def record(name, x):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / (name + ".json")).open("x") as fp:
        json.dump(x, fp, indent=2, allow_nan=False)
        fp.write("\n")


if __name__ == "__main__":
    t.set_num_threads(1)
    if sys.argv[1:] == ["calibrate"]:
        record("calibration", calibrate())
    else:
        run(int(sys.argv[1]), sys.argv[2])
